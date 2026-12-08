import contextlib
import gc
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types
import uuid
import weakref
from unittest import mock

import safetensors.torch
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_toy_base_model():
    import comfy.conds
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling

    class ToyDiffusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(4, 4, 1, bias=False)
            with torch.no_grad():
                self.proj.weight.zero_()
            self.dtype = torch.float32

        def forward(self, x, timesteps, context=None, **kwargs):
            return self.proj(x)

    class ToyConfig:
        unet_config = {"model_channels": 4}
        manual_cast_dtype = None
        sampling_settings = {}

        def custom_operations(self):
            return None

    class ToyBaseModel(comfy.model_base.BaseModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.diffusion_model = ToyDiffusion()
            self.model_config = ToyConfig()
            self.model_type = comfy.model_base.ModelType.EPS
            self.model_sampling = type("ToySampling", (comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS), {})()
            self.latent_format = comfy.latent_formats.SD15()
            self.memory_usage_factor = 1.0
            self.memory_usage_factor_conds = ()
            self.manual_cast_dtype = None
            self.device = torch.device("cpu")
            self.current_patcher = None
            self.concat_keys = ()
            self.adm_channels = 0

        def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
            return self.diffusion_model(x, t)

        def extra_conds(self, **kwargs):
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                return {"c_crossattn": comfy.conds.CONDCrossAttn(cross_attn)}
            return {}

    base = ToyBaseModel()
    patcher = comfy.model_patcher.ModelPatcher(
        base,
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )
    return base, patcher


def save_identity_lora(path, scale=1.0):
    # Delta = up @ down = scale * I_4 (shape [4, 4, 1, 1] for 1x1 Conv2d)
    down = torch.eye(4).view(4, 4, 1, 1)
    up = (torch.eye(4) * scale).view(4, 4, 1, 1)
    safetensors.torch.save_file(
        {
            "lora_unet_proj.lora_down.weight": down,
            "lora_unet_proj.lora_up.weight": up,
            "lora_unet_proj.alpha": torch.tensor(4.0),
        },
        path,
    )


def run_checks():
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import extra_networks_lora
    import networks
    import comfy.conds
    import comfy.samplers
    from modules import extra_networks, sd_models, shared
    from modules_forge import lora_hooks, sampling_host

    checks = {}

    # 1. Schedule parser checks
    checks["parse_lora_schedule supports start/end, @pct, @step, and weight list syntaxes"] = (
        lora_hooks.parse_lora_schedule(start=0.2, end=0.8, base_weight=1.0) == [(0.0, 0.0), (0.2, 1.0), (0.8, 0.0)]
        and lora_hooks.parse_lora_schedule(schedule="1.0@0;0.4@0.5") == [(0.0, 1.0), (0.5, 0.4)]
        and lora_hooks.parse_lora_schedule(schedule="1.0@0, 0.5@10", total_steps=20) == [(0.0, 1.0), (0.5, 0.5)]
        and [round(p, 4) for p, _ in lora_hooks.parse_lora_schedule(schedule="1.0;0.5;0.0")] == [0.0, 0.3333, 0.6667]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        lora_pos_path = os.path.join(tmpdir, "lora_pos.safetensors")
        lora_neg_path = os.path.join(tmpdir, "lora_neg.safetensors")
        save_identity_lora(lora_pos_path, scale=1.0)
        save_identity_lora(lora_neg_path, scale=-1.0)

        # 2. ExtraNetworkLora.activate parses <lora:test:1.0:start=0.2:end=0.8> and <lora:test:1.0@0;0.4@0.5>
        def make_fake_nod(name, path):
            return types.SimpleNamespace(
                name=name,
                filename=path,
                shorthash="abcd1234",
                read_hash=lambda: None,
            )

        fake_avail = {
            "test": make_fake_nod("test", lora_pos_path),
        }
        dummy_sd_model = types.SimpleNamespace(
            forge_objects=types.SimpleNamespace(unet=make_toy_base_model()[1], clip=None),
            forge_objects_original=types.SimpleNamespace(unet=make_toy_base_model()[1], clip=None),
            forge_objects_after_applying_lora=types.SimpleNamespace(unet=make_toy_base_model()[1], clip=None),
            current_lora_hash="",
            lora_matched_keys={},
        )
        ext = extra_networks_lora.ExtraNetworkLora()

        def parse_and_activate(prompt_text):
            p = types.SimpleNamespace(
                all_prompts=[prompt_text],
                steps=20,
                sd_model=dummy_sd_model,
                extra_generation_params={},
                is_hr_pass=False,
            )
            prompts, parsed = extra_networks.parse_prompts([prompt_text])
            params_list = parsed.get("lora", [])
            with mock.patch.dict(networks.available_networks, fake_avail, clear=True), \
                 mock.patch.dict(networks.available_network_aliases, fake_avail, clear=True), \
                 mock.patch.object(networks, "load_networks", lambda *a, **kw: None), \
                 mock.patch.object(sd_models.model_data, "sd_model", dummy_sd_model), \
                 mock.patch.dict(shared.opts.data, {"sd_lora": "None", "lora_add_hashes_to_infotext": True}):
                ext.activate(p, params_list)
            return p

        p_range = parse_and_activate("a cat <lora:test:1.0:start=0.2:end=0.8>")
        p_at = parse_and_activate("a cat <lora:test:1.0@0;0.4@0.5>")
        kf_range = [(round(k.start_percent, 4), k.strength) for k in p_range._lora_hook_specs[0].hook_group.hooks[0].hook_keyframe.keyframes]
        kf_at = [(round(k.start_percent, 4), k.strength) for k in p_at._lora_hook_specs[0].hook_group.hooks[0].hook_keyframe.keyframes]
        checks["ExtraNetworkLora.activate parses :start=:end= and w@pct without touching static load_networks"] = (
            len(p_range._lora_hook_specs) == 1
            and kf_range == [(0.0, 0.0), (0.2, 1.0), (0.8, 0.0)]
            and len(p_at._lora_hook_specs) == 1
            and kf_at == [(0.0, 1.0), (0.5, 0.4)]
            and p_range.extra_generation_params.get("Lora hashes") == "test: abcd1234"
        )

        # 3. End-to-end step-scheduled LoRA (start=0.0, end=0.5) via CFGGuider + _a1111_conditioning_modifier
        base, patcher = make_toy_base_model()
        orig_weight = base.diffusion_model.proj.weight.detach().clone()
        spec_sched = lora_hooks.LoraHookSpec(
            name="pos",
            filename=lora_pos_path,
            hook_group=lora_hooks.build_lora_hook_group(
                lora_pos_path,
                strength_model=1.0,
                strength_clip=0.0,
                keyframes=lora_hooks.parse_lora_schedule(start=0.0, end=0.5, base_weight=1.0),
            ),
        )
        hooked_unet = lora_hooks.install_on_unet(patcher, [spec_sched])
        guider = sampling_host.a1111_guider(hooked_unet)
        sigmas = torch.tensor([14.0, 10.0, 5.0, 1.0, 0.0])

        # Run a custom comfy.samplers.Sampler that captures step outputs through calc_cond_batch + conditioning_modifier
        step_outputs = []

        class InspectSampler(comfy.samplers.Sampler):
            def sample(self, model_wrap, sigmas_in, extra_args, callback, noise_in, latent_image=None, denoise_mask=None, disable_pbar=False):
                x_probe = torch.ones(1, 4, 4, 4)
                m_opts = dict(extra_args["model_options"])
                m_opts["registered_hooks"] = extra_args["model_options"].get("registered_hooks")
                cond_base = [{
                    "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
                    "uuid": uuid.uuid4(),
                }]
                uncond_base = [{
                    "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
                    "uuid": uuid.uuid4(),
                }]
                for s_val in sigmas_in[:-1]:
                    t_tensor = s_val.unsqueeze(0)
                    _, _, _, u_p, c_p, _, m_opts_step, _ = lora_hooks._a1111_conditioning_modifier(
                        model_wrap.inner_model, x_probe, t_tensor, uncond_base, cond_base, 1.0, m_opts, 0
                    )
                    (pred,) = comfy.samplers.calc_cond_batch(model_wrap.inner_model, [c_p], x_probe, t_tensor, m_opts_step)
                    step_outputs.append((float(s_val), pred.mean().item()))
                return x_probe

        noise = torch.zeros(1, 4, 4, 4)
        guider.sample(noise, torch.zeros_like(noise), InspectSampler(), sigmas, seed=0)

        # First step (sigma=14.0, pct < 0.5) has LoRA active (~1.0), final step (sigma=1.0, pct >= 0.5) has LoRA 0.0
        checks["step-scheduled LoRA active at high sigma, 0.0 at low sigma, and base weights restored after sampling"] = (
            abs(step_outputs[0][1] - 1.0) < 1e-5
            and abs(step_outputs[-1][1] - 0.0) < 1e-5
            and torch.equal(base.diffusion_model.proj.weight, orig_weight)
        )

        # 4. Spatial masking: mask="left" (+1.0) and mask="right" (-1.0) on A1111 modifier + calc_cond_batch
        base2, patcher2 = make_toy_base_model()
        spec_left = lora_hooks.LoraHookSpec(
            name="left_lora",
            filename=lora_pos_path,
            hook_group=lora_hooks.build_lora_hook_group(lora_pos_path, strength_model=1.0, strength_clip=0.0),
            mask_spec="left",
        )
        spec_right = lora_hooks.LoraHookSpec(
            name="right_lora",
            filename=lora_neg_path,
            hook_group=lora_hooks.build_lora_hook_group(lora_neg_path, strength_model=1.0, strength_clip=0.0),
            mask_spec="right",
        )
        hooked_unet2 = lora_hooks.install_on_unet(patcher2, [spec_left, spec_right])
        guider2 = sampling_host.a1111_guider(hooked_unet2)
        masked_result = {}

        class MaskSampler(comfy.samplers.Sampler):
            def sample(self, model_wrap, sigmas_in, extra_args, callback, noise_in, latent_image=None, denoise_mask=None, disable_pbar=False):
                x_probe = torch.ones(1, 4, 4, 4)
                m_opts = dict(extra_args["model_options"])
                m_opts["registered_hooks"] = extra_args["model_options"].get("registered_hooks")
                cond_base = [{
                    "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
                    "uuid": uuid.uuid4(),
                }]
                uncond_base = [{
                    "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
                    "uuid": uuid.uuid4(),
                }]
                t_tensor = sigmas_in[0].unsqueeze(0)
                _, _, _, u_p, c_p, _, m_opts_step, _ = lora_hooks._a1111_conditioning_modifier(
                    model_wrap.inner_model, x_probe, t_tensor, uncond_base, cond_base, 1.0, m_opts, 0
                )
                (pred,) = comfy.samplers.calc_cond_batch(model_wrap.inner_model, [c_p], x_probe, t_tensor, m_opts_step)
                masked_result["left"] = pred[:, :, :, :2].mean().item()
                masked_result["right"] = pred[:, :, :, 2:].mean().item()
                return x_probe

        guider2.sample(torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4), MaskSampler(), sigmas, seed=0)
        checks["spatial masking applies +1 delta on left half and -1 delta on right half"] = (
            abs(masked_result.get("left", 0.0) - 1.0) < 1e-5
            and abs(masked_result.get("right", 0.0) - (-1.0)) < 1e-5
        )

        # 5. Native apply_hooks_to_comfy_conds attaches hooks and spatial masks cleanly
        p_native = types.SimpleNamespace(_lora_hook_specs=[spec_left, spec_right], height=64, width=64)
        nat_pos = [[torch.zeros(1, 2, 4), {}]]
        nat_neg = [[torch.zeros(1, 2, 4), {}]]
        pos_out, neg_out = lora_hooks.apply_hooks_to_comfy_conds(p_native, nat_pos, nat_neg)
        checks["apply_hooks_to_comfy_conds builds masked branches plus default fallback"] = (
            len(pos_out) == 3
            and pos_out[0][1]["mask"].shape == (1, 8, 8)
            and pos_out[2][1].get("default") is True
            and len(neg_out) == 3
        )

        # 6. End-to-end ExtraNetworkLora.activate with real NetworkOnDisk + uncond default + TE load_networks forwarding
        import network
        real_nod = network.NetworkOnDisk("real_test", lora_pos_path)
        real_nod.read_hash()
        loaded_calls = []
        def fake_load_networks(n_list, te_list, unet_list, dyn_list):
            loaded_calls.append((list(n_list), list(te_list), list(unet_list), list(dyn_list)))

        real_avail = {"real_test": real_nod}
        p_real = types.SimpleNamespace(
            all_prompts=["a cat <lora:real_test:0.8:start=0.2:end=0.8>"],
            steps=20,
            sd_model=dummy_sd_model,
            extra_generation_params={},
            is_hr_pass=False,
        )
        _, parsed_real = extra_networks.parse_prompts(p_real.all_prompts)
        p_masked = types.SimpleNamespace(
            all_prompts=["a cat <lora:real_test:1.0:mask=left>"],
            steps=20,
            sd_model=dummy_sd_model,
            extra_generation_params={},
            is_hr_pass=False,
        )
        _, parsed_masked = extra_networks.parse_prompts(p_masked.all_prompts)

        with mock.patch.dict(networks.available_networks, real_avail, clear=True), \
             mock.patch.dict(networks.available_network_aliases, real_avail, clear=True), \
             mock.patch.object(networks, "load_networks", side_effect=fake_load_networks), \
             mock.patch.object(sd_models.model_data, "sd_model", dummy_sd_model), \
             mock.patch.dict(shared.opts.data, {"sd_lora": "None", "lora_add_hashes_to_infotext": True}):
            ext.activate(p_real, parsed_real.get("lora", []))
            ext.activate(p_masked, parsed_masked.get("lora", []))

        checks["real NetworkOnDisk activate populates hashes, forwards unmasked TE with unet=0, and defaults masked uncond=False"] = (
            len(p_real._lora_hook_specs) == 1
            and p_real._lora_hook_specs[0].apply_to_uncond is True
            and loaded_calls[0] == (["real_test"], [0.8], [0.0], [None])
            and "real_test" in p_real.lora_hashes
            and len(p_masked._lora_hook_specs) == 1
            and p_masked._lora_hook_specs[0].apply_to_uncond is False
            and loaded_calls[1] == ([], [], [], [])
        )

        # 7. subprompt_index=0 with apply_to_uncond=True vs False on uncond u_p
        base_u, patcher_u = make_toy_base_model()
        spec_u_true = lora_hooks.LoraHookSpec(
            name="u_true",
            filename=lora_pos_path,
            hook_group=lora_hooks.build_lora_hook_group(lora_pos_path, strength_model=1.0, strength_clip=0.0),
            apply_to_uncond=True,
            subprompt_index=0,
        )
        spec_u_false = lora_hooks.LoraHookSpec(
            name="u_false",
            filename=lora_pos_path,
            hook_group=lora_hooks.build_lora_hook_group(lora_pos_path, strength_model=1.0, strength_clip=0.0),
            apply_to_uncond=False,
            subprompt_index=0,
        )
        u_cond_base = [{
            "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
            "uuid": uuid.uuid4(),
        }]
        c_cond_base = [{
            "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
            "uuid": uuid.uuid4(),
        }]
        unet_u_true = lora_hooks.install_on_unet(patcher_u.clone(), [spec_u_true])
        m_opts_true = dict(unet_u_true.model_options)
        reg_true = comfy.hooks.HookGroup.combine_all_hooks([spec_u_true.hook_group])
        m_opts_true["registered_hooks"] = reg_true
        _, _, _, u_p_true, _, _, _, _ = lora_hooks._a1111_conditioning_modifier(
            unet_u_true.model, torch.zeros(1, 4, 4, 4), torch.tensor([1.0]), u_cond_base, c_cond_base, 1.0, m_opts_true, 0
        )
        unet_u_false = lora_hooks.install_on_unet(patcher_u.clone(), [spec_u_false])
        m_opts_false = dict(unet_u_false.model_options)
        m_opts_false["registered_hooks"] = comfy.hooks.HookGroup.combine_all_hooks([spec_u_false.hook_group])
        _, _, _, u_p_false, _, _, _, _ = lora_hooks._a1111_conditioning_modifier(
            unet_u_false.model, torch.zeros(1, 4, 4, 4), torch.tensor([1.0]), u_cond_base, c_cond_base, 1.0, m_opts_false, 0
        )
        checks["subprompt_index=0 applies to u_p when apply_to_uncond=True and skips u_p when False"] = (
            "hooks" in u_p_true[0]
            and len(u_p_true[0]["hooks"].hooks) == 1
            and "hooks" not in u_p_false[0]
        )

        # 8. mask= with text encoder keys emits notice via native_pipeline.notice
        lora_te_path = os.path.join(tmpdir, "withte.safetensors")
        safetensors.torch.save_file(
            {
                "lora_unet_proj.lora_down.weight": torch.eye(4).view(4, 4, 1, 1),
                "lora_unet_proj.lora_up.weight": torch.eye(4).view(4, 4, 1, 1),
                "lora_unet_proj.alpha": torch.tensor(4.0),
                "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": torch.eye(4),
                "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_up.weight": torch.eye(4),
                "lora_te_text_model_encoder_layers_0_mlp_fc1.alpha": torch.tensor(4.0),
            },
            lora_te_path,
        )
        te_nod = network.NetworkOnDisk("withte", lora_te_path)
        te_nod.read_hash()
        p_te = types.SimpleNamespace(
            all_prompts=["a cat <lora:withte:0.8:mask=left>"],
            steps=20,
            sd_model=dummy_sd_model,
            extra_generation_params={},
            is_hr_pass=False,
            comments={},
        )
        p_te.comment = lambda text: p_te.comments.__setitem__(text, 1)
        _, parsed_te = extra_networks.parse_prompts(p_te.all_prompts)
        te_avail = {"withte": te_nod}
        with mock.patch.dict(networks.available_networks, te_avail, clear=True), \
             mock.patch.dict(networks.available_network_aliases, te_avail, clear=True), \
             mock.patch.object(networks, "load_networks", side_effect=fake_load_networks), \
             mock.patch.object(sd_models.model_data, "sd_model", dummy_sd_model), \
             mock.patch.dict(shared.opts.data, {"sd_lora": "None", "lora_add_hashes_to_infotext": True}):
            ext.activate(p_te, parsed_te.get("lora", []))
        exp_notice = "LoRA withte: mask= applies to the diffusion model only, text encoder weights skipped"
        checks["mask= on LoRA with text encoder keys emits diffusion-only notice in native_notices and p.comments"] = (
            getattr(p_te, "native_notices", set()) == {exp_notice}
            and exp_notice in p_te.comments
        )

        # 9. Full real tag parsing via extra_networks.parse_prompts + ExtraNetworkLora.activate and hires hr_second_pass_steps
        x_nod = network.NetworkOnDisk("x", lora_pos_path)
        x_nod.read_hash()
        x_avail = {"x": x_nod}

        def activate_tag(tag_text, *, is_hr_pass=False, steps=20, hr_second_pass_steps=0):
            p_tag = types.SimpleNamespace(
                all_prompts=[f"a cat {tag_text}"],
                steps=steps,
                hr_second_pass_steps=hr_second_pass_steps,
                sd_model=dummy_sd_model,
                extra_generation_params={},
                is_hr_pass=is_hr_pass,
                comments={},
            )
            p_tag.comment = lambda text: p_tag.comments.__setitem__(text, 1)
            _, parsed_tag = extra_networks.parse_prompts(p_tag.all_prompts)
            with mock.patch.dict(networks.available_networks, x_avail, clear=True), \
                 mock.patch.dict(networks.available_network_aliases, x_avail, clear=True), \
                 mock.patch.object(networks, "load_networks", side_effect=fake_load_networks), \
                 mock.patch.object(sd_models.model_data, "sd_model", dummy_sd_model), \
                 mock.patch.dict(shared.opts.data, {"sd_lora": "None", "lora_add_hashes_to_infotext": True}):
                ext.activate(p_tag, parsed_tag.get("lora", []))
            return p_tag

        def kfs(p_tag):
            return [
                (round(k.start_percent, 4), k.strength)
                for k in p_tag._lora_hook_specs[0].hook_group.hooks[0].hook_keyframe.keyframes
            ]

        p_pos_at = activate_tag("<lora:x:0.8@0.0,0.2@0.5>")
        p_sched = activate_tag("<lora:x:1.0:schedule=0.8@0.0,0.2@0.5>")
        p_se = activate_tag("<lora:x:0.8:start=0.25:end=0.75>")
        p_box = activate_tag("<lora:x:0.8:mask=0,0,0.5,1>")
        p_hr_step = activate_tag("<lora:x:0.8@0,0.2@5>", is_hr_pass=True, steps=20, hr_second_pass_steps=10)
        box_mask = lora_hooks.resolve_mask_tensor(p_box._lora_hook_specs[0].mask_spec, 8, 8)
        checks["real <lora:...> tags support w@pct, schedule=w@pct, start/end, mask=box, and hires hr_second_pass_steps"] = (
            kfs(p_pos_at) == [(0.0, 0.8), (0.5, 0.2)]
            and kfs(p_sched) == [(0.0, 0.8), (0.5, 0.2)]
            and kfs(p_se) == [(0.0, 0.0), (0.25, 1.0), (0.75, 0.0)]
            and box_mask.shape == (1, 8, 8)
            and torch.equal(box_mask[:, :, :4], torch.ones((1, 8, 4)))
            and torch.equal(box_mask[:, :, 4:], torch.zeros((1, 8, 4)))
            and kfs(p_hr_step) == [(0.0, 0.8), (0.5, 0.2)]
        )

        # 10. Dynamic VRAM (AIMDO): DynamicUnetPatcher delegate caching, A1111 + native paths, and reload helpers
        import comfy.model_management
        import comfy.model_patcher
        import comfy_aimdo.host_buffer
        from modules_forge import forge_loader, role_loader, sampling_link, unet_patcher

        factory_calls = []

        def fake_unet_factory(disable_dynamic=False):
            factory_calls.append(disable_dynamic)
            b_fresh, p_fresh = make_toy_base_model()
            b_fresh.requires_grad_(False)
            return p_fresh

        with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()):
            with mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
                dyn_base, _ = make_toy_base_model()
                dyn_mp = comfy.model_patcher.ModelPatcherDynamic(dyn_base, torch.device("cpu"), torch.device("cpu"))
                dyn_mp.cached_patcher_init = (fake_unet_factory, ())
                root_dyn = unet_patcher.UnetPatcher.from_model_patcher(dyn_mp)

                from_mp_ok = (
                    type(root_dyn) is unet_patcher.DynamicUnetPatcher
                    and root_dyn.is_dynamic()
                    and root_dyn.cached_patcher_init == dyn_mp.cached_patcher_init
                )

                root_dyn.extra_concat_condition = "keep_concat"
                root_dyn.controlnet_linked_list = "keep_cn"
                root_dyn.add_patches({"diffusion_model.proj.weight": (torch.zeros(4, 4, 1, 1),)}, strength_patch=1.0)

                child0 = root_dyn.clone()
                child1 = root_dyn.clone()
                child2 = root_dyn.clone()

            no_hooks_unet = lora_hooks.install_on_unet(child0, [])
            no_hooks_ok = (
                type(no_hooks_unet) is unet_patcher.DynamicUnetPatcher
                and no_hooks_unet.is_dynamic()
                and len(factory_calls) == 0
            )

            spec_dyn = lora_hooks.LoraHookSpec(
                name="dyn_pos",
                filename=lora_pos_path,
                hook_group=lora_hooks.build_lora_hook_group(
                    lora_pos_path,
                    strength_model=1.0,
                    strength_clip=0.0,
                    keyframes=lora_hooks.parse_lora_schedule(start=0.5, base_weight=1.0),
                ),
            )

            del1 = lora_hooks.install_on_unet(child1, [spec_dyn])
            guider_dyn = sampling_host.a1111_guider(del1)
            guider_dyn.sample(torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4), InspectSampler(), sigmas, seed=0)

            nat_pos_hooked = comfy.hooks.set_hooks_for_conditioning([[torch.zeros(1, 2, 4), {}]], spec_dyn.hook_group)
            nat_neg_plain = [[torch.zeros(1, 2, 4), {}]]
            guider_nat = comfy.samplers.CFGGuider(child2)
            guider_nat.set_conds(nat_pos_hooked, nat_neg_plain)
            del2 = guider_nat.model_patcher
            guider_nat.sample(
                torch.zeros(1, 4, 4, 4),
                torch.zeros(1, 4, 4, 4),
                comfy.samplers.sampler_object("euler"),
                torch.tensor([1.0, 0.0]),
                seed=0,
            )

            checks["DynamicUnetPatcher preserves cached_patcher_init, keeps DynamicUnetPatcher without hooks, and shares cached UnetPatcher delegate across A1111 and native hook paths"] = (
                from_mp_ok
                and no_hooks_ok
                and type(del1) is unet_patcher.UnetPatcher
                and not del1.is_dynamic()
                and "diffusion_model.proj.weight" in del1.patches
                and del1.extra_concat_condition == "keep_concat"
                and del1.controlnet_linked_list == "keep_cn"
                and factory_calls == [True]
                and type(del2) is unet_patcher.UnetPatcher
                and not del2.is_dynamic()
                and del2.hook_backup is del1.hook_backup
                and del1.hook_backup == {}
                and del2.hook_backup == {}
            )

        observed_reload = []

        def fake_load_diffusion(sd, model_options=None, metadata=None, disable_dynamic=False):
            observed_reload.append(("role", disable_dynamic, torch.is_inference_mode_enabled()))
            _, p_reloaded = make_toy_base_model()
            p_reloaded.model.requires_grad_(True)
            return p_reloaded

        def fake_guess_config(sd, **kwargs):
            observed_reload.append(("ckpt", kwargs.get("disable_dynamic"), torch.is_inference_mode_enabled()))
            _, p_reloaded = make_toy_base_model()
            p_reloaded.model.requires_grad_(True)
            return (p_reloaded, None, None, None)

        with torch.inference_mode(), \
             mock.patch.object(comfy.utils, "load_torch_file", return_value=({}, {})), \
             mock.patch.object(comfy.sd, "load_diffusion_model_state_dict", side_effect=fake_load_diffusion), \
             mock.patch.object(forge_loader._comfy, "convert_checkpoint", side_effect=lambda x: x), \
             mock.patch.object(forge_loader._comfy, "load_state_dict_guess_config", side_effect=fake_guess_config):
            reloaded_role = role_loader._reload_role_diffusion_model(
                "dummy_role.safetensors",
                {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
                disable_dynamic=True,
            )
            reloaded_ckpt = forge_loader._reload_checkpoint_unet(
                "dummy_ckpt.safetensors",
                {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
                v_prediction=False,
                disable_dynamic=True,
            )

        checks["_reload_role_diffusion_model and _reload_checkpoint_unet load non-dynamic patchers outside inference_mode with requires_grad=False"] = (
            observed_reload == [("role", True, False), ("ckpt", True, False)]
            and not reloaded_role.is_dynamic()
            and not reloaded_ckpt.is_dynamic()
            and all(not p.requires_grad for p in reloaded_role.model.parameters())
            and all(not p.requires_grad for p in reloaded_ckpt.model.parameters())
        )

        # 11. LoadedModel(del1) switches to persistent classic root patcher on gc.collect(), with one-time notice
        def make_fresh_dynamic_root():
            def _fresh_factory(disable_dynamic=False):
                _, p_fresh = make_toy_base_model()
                p_fresh.model.requires_grad_(False)
                return p_fresh

            with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
                 mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
                b_dyn, _ = make_toy_base_model()
                mp_dyn = comfy.model_patcher.ModelPatcherDynamic(b_dyn, torch.device("cpu"), torch.device("cpu"))
                mp_dyn.cached_patcher_init = (_fresh_factory, ())
                return unet_patcher.UnetPatcher.from_model_patcher(mp_dyn)

        root_notice = make_fresh_dynamic_root()
        with mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            c_n1 = root_notice.clone()
            c_n2 = root_notice.clone()
        buf1 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            d_n1 = lora_hooks.install_on_unet(c_n1, [spec_dyn])
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            d_n2 = lora_hooks.install_on_unet(c_n2, [spec_dyn])
        out1 = buf1.getvalue()
        out2 = buf2.getvalue()
        notice_prefix = "Notice: LoRA hooks with dynamic VRAM loaded a classic copy"
        notice_suffix = "GiB in RAM while hooked generations run"
        lm_del = comfy.model_management.LoadedModel(d_n1)
        lm_del.real_model = weakref.ref(d_n1.model)
        del c_n1, d_n1, c_n2, d_n2
        gc.collect()
        model_matches_real = lm_del.model is not None and lm_del.model.model is lm_del.real_model()
        checks["LoadedModel(delegate) switches to non-dynamic root patcher after gc and prints notice once"] = (
            out1.count(notice_prefix) == 1
            and notice_suffix in out1
            and out2.count(notice_prefix) == 0
            and lm_del.model is not None
            and type(lm_del.model) is unet_patcher.UnetPatcher
            and not lm_del.model.is_dynamic()
            and lm_del.model is root_notice._non_dynamic_root_patcher
            and model_matches_real
        )

        # 12. free_memory and unload_models_of detach the classic delegate without detaching the dynamic root
        from modules_forge import forge_memory

        root_mem = make_fresh_dynamic_root()
        with mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            c_tmp = root_mem.clone()
        with contextlib.redirect_stdout(io.StringIO()):
            del_tmp = c_tmp.get_non_dynamic_delegate()

        saved_loaded_models = list(comfy.model_management.current_loaded_models)
        try:
            lm_dyn = comfy.model_management.LoadedModel(root_mem)
            lm_dyn.real_model = weakref.ref(root_mem.model)
            lm_classic = comfy.model_management.LoadedModel(del_tmp)
            lm_classic.real_model = weakref.ref(del_tmp.model)
            lm_classic.model_finalizer = weakref.finalize(del_tmp.model, lambda: None)
            comfy.model_management.current_loaded_models[:] = [lm_dyn, lm_classic]
            del c_tmp, del_tmp
            gc.collect()

            classic_root = root_mem._non_dynamic_root_patcher
            switched_to_classic_root = lm_classic.model is classic_root

            with mock.patch.object(classic_root, "detach", wraps=classic_root.detach) as spy_classic_detach, \
                 mock.patch.object(root_mem, "detach", wraps=root_mem.detach) as spy_dyn_detach:
                comfy.model_management.free_memory(1e30, root_mem.load_device, keep_loaded=[lm_dyn])
                free_mem_ok = (
                    spy_classic_detach.call_count == 1
                    and spy_dyn_detach.call_count == 0
                    and lm_classic not in comfy.model_management.current_loaded_models
                    and lm_dyn in comfy.model_management.current_loaded_models
                )

                lm_classic2 = comfy.model_management.LoadedModel(classic_root)
                lm_classic2.real_model = weakref.ref(classic_root.model)
                lm_classic2.model_finalizer = weakref.finalize(classic_root.model, lambda: None)
                _, other_patcher = make_toy_base_model()
                lm_other = comfy.model_management.LoadedModel(other_patcher)
                lm_other.real_model = weakref.ref(other_patcher.model)
                lm_other.model_finalizer = weakref.finalize(other_patcher.model, lambda: None)
                comfy.model_management.current_loaded_models[:] = [lm_classic2, lm_other]

                sd_model_1 = types.SimpleNamespace(
                    forge_objects_original=types.SimpleNamespace(unet=root_mem),
                )
                with mock.patch.object(other_patcher, "detach", wraps=other_patcher.detach) as spy_other_detach:
                    forge_memory.unload_models_of(sd_model_1)
                    unload_of_ok = (
                        spy_classic_detach.call_count == 2
                        and spy_other_detach.call_count == 0
                        and lm_classic2 not in comfy.model_management.current_loaded_models
                        and lm_other in comfy.model_management.current_loaded_models
                    )
        finally:
            comfy.model_management.current_loaded_models[:] = saved_loaded_models

        checks["free_memory and unload_models_of detach classic delegate while keeping dynamic root or other checkpoints"] = (
            switched_to_classic_root and free_mem_ok and unload_of_ok
        )

        # 13. P5: exact numeric equality vs classic, release on unhooked generation, v_prediction reload, and model_wrap repoint
        root_eq = make_fresh_dynamic_root()
        _, classic_eq_base = make_toy_base_model()
        classic_eq = unet_patcher.UnetPatcher.from_model_patcher(classic_eq_base)

        spec_eq = lora_hooks.LoraHookSpec(
            name="eq_pos",
            filename=lora_pos_path,
            hook_group=lora_hooks.build_lora_hook_group(
                lora_pos_path,
                strength_model=1.0,
                strength_clip=0.0,
                keyframes=lora_hooks.parse_lora_schedule(start=0.5, base_weight=1.0),
            ),
        )
        with mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            c_eq = root_eq.clone()
        with contextlib.redirect_stdout(io.StringIO()):
            u_dyn_eq = lora_hooks.install_on_unet(c_eq, [spec_eq])
        u_cls_eq = lora_hooks.install_on_unet(classic_eq.clone(), [spec_eq])

        eq_sigmas = torch.tensor([14.0, 5.0, 1.0, 0.0])
        eq_noise = torch.ones((1, 4, 4, 4))
        eq_latent = torch.zeros((1, 4, 4, 4))
        fixed_c_uuid = uuid.UUID(int=1)
        fixed_u_uuid = uuid.UUID(int=2)

        class EqSampler(comfy.samplers.Sampler):
            def sample(self, model_wrap, sigmas_in, extra_args, callback, noise_in, latent_image=None, denoise_mask=None, disable_pbar=False):
                x_cur = noise_in.clone()
                m_opts = dict(extra_args["model_options"])
                cond_base = [{
                    "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
                    "uuid": fixed_c_uuid,
                }]
                uncond_base = [{
                    "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))},
                    "uuid": fixed_u_uuid,
                }]
                for step_i in range(len(sigmas_in) - 1):
                    t_cur = sigmas_in[step_i].unsqueeze(0)
                    _, _, _, u_step, c_step, _, m_opts_step, _ = lora_hooks._a1111_conditioning_modifier(
                        model_wrap.inner_model, x_cur, t_cur, uncond_base, cond_base, 1.0, m_opts, 0
                    )
                    (pred_c, pred_u) = comfy.samplers.calc_cond_batch(
                        model_wrap.inner_model, [c_step, u_step], x_cur, t_cur, m_opts_step
                    )
                    x_cur = x_cur + pred_c - 0.5 * pred_u
                return x_cur

        g_dyn_eq = sampling_host.a1111_guider(u_dyn_eq)
        out_dyn_eq = g_dyn_eq.sample(eq_noise.clone(), eq_latent.clone(), EqSampler(), eq_sigmas, seed=0)
        g_cls_eq = sampling_host.a1111_guider(u_cls_eq)
        out_cls_eq = g_cls_eq.sample(eq_noise.clone(), eq_latent.clone(), EqSampler(), eq_sigmas, seed=0)

        root_rel = make_fresh_dynamic_root()
        with mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            c_rel = root_rel.clone()
        model_wrap_dummy = types.SimpleNamespace(model_patcher=c_rel)
        p_hooked = types.SimpleNamespace(
            sd_model=types.SimpleNamespace(
                forge_objects=types.SimpleNamespace(unet=c_rel),
                forge_objects_original=types.SimpleNamespace(unet=root_rel),
            ),
            sampler=types.SimpleNamespace(model_wrap=model_wrap_dummy),
            _lora_hook_specs=[spec_eq],
        )
        with contextlib.redirect_stdout(io.StringIO()):
            sampling_link.patch_unet(p_hooked)
        patch_unet_repointed = (
            not p_hooked.sd_model.forge_objects.unet.is_dynamic()
            and model_wrap_dummy.model_patcher is p_hooked.sd_model.forge_objects.unet
        )

        detached_calls = []
        root_patcher_id = id(root_rel._non_dynamic_root_patcher)
        orig_unet_detach = unet_patcher.UnetPatcher.detach

        def tracked_detach(self_patcher, unpatch_all=True):
            detached_calls.append((id(self_patcher), unpatch_all))
            return orig_unet_detach(self_patcher, unpatch_all)

        saved_lm_rel = list(comfy.model_management.current_loaded_models)
        try:
            lm_rel = comfy.model_management.LoadedModel(root_rel._non_dynamic_root_patcher)
            lm_rel.real_model = weakref.ref(root_rel._non_dynamic_root_patcher.model)
            lm_rel.model_finalizer = weakref.finalize(root_rel._non_dynamic_root_patcher.model, lambda: None)
            comfy.model_management.current_loaded_models[:] = [lm_rel]
            # Keep zero strong local references to _non_dynamic_root_patcher so premature clearing drops it before free_memory
            del c_rel, model_wrap_dummy, p_hooked
            gc.collect()
            p_unhooked = types.SimpleNamespace(
                sd_model=types.SimpleNamespace(
                    forge_objects=types.SimpleNamespace(unet=root_rel),
                    forge_objects_original=types.SimpleNamespace(unet=root_rel),
                ),
                sampler=None,
                _lora_hook_specs=[],
            )
            with mock.patch.object(unet_patcher.UnetPatcher, "detach", tracked_detach):
                sampling_link.patch_unet(p_unhooked)
                unhooked_released = (
                    (root_patcher_id, True) in detached_calls
                    and root_rel.non_dynamic_delegate_model is None
                    and root_rel._non_dynamic_root_patcher is None
                    and lm_rel not in comfy.model_management.current_loaded_models
                )
        finally:
            comfy.model_management.current_loaded_models[:] = saved_lm_rel

        with mock.patch.object(comfy.utils, "load_torch_file", return_value=({}, {})), \
             mock.patch.object(forge_loader._comfy, "convert_checkpoint", side_effect=lambda x: x), \
             mock.patch.object(forge_loader._comfy, "load_state_dict_guess_config", side_effect=fake_guess_config):
            vpred_unet = forge_loader._reload_checkpoint_unet(
                "dummy_vpred.safetensors",
                {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
                v_prediction=True,
                disable_dynamic=True,
            )

        checks["DynamicUnetPatcher matches classic sampling exactly, patch_unet repoints/releases delegate, and v_prediction reload sets V_PREDICTION"] = (
            torch.equal(out_dyn_eq, out_cls_eq)
            and not torch.equal(out_dyn_eq, eq_noise)
            and patch_unet_repointed
            and unhooked_released
            and isinstance(vpred_unet.model.model_sampling, comfy.model_sampling.V_PREDICTION)
        )

        # 14. cast_to_archived_model_dtypes and delegate/classic loaders cast lazy weights to archived dtypes outside inference_mode
        import comfy.memory_management
        import comfy.ops
        import comfy.quant_ops

        with mock.patch.object(comfy.memory_management, "aimdo_enabled", True):
            lazy_linear = comfy.ops.disable_weight_init.Linear(4, 4, bias=True, dtype=torch.float16)
            lazy_linear.load_state_dict(
                {"weight": torch.eye(4, dtype=torch.float32), "bias": torch.ones(4, dtype=torch.float32)},
                assign=True,
            )
            pre_cast_fp32 = (
                lazy_linear.weight.dtype == torch.float32
                and lazy_linear.bias.dtype == torch.float32
                and lazy_linear.weight_comfy_model_dtype == torch.float16
            )
            try:
                lazy_linear(torch.ones((1, 4), dtype=torch.float16))
                pre_cast_failed_mismatch = False
            except RuntimeError:
                pre_cast_failed_mismatch = True

            fp8_to_bf16 = comfy.ops.disable_weight_init.Linear(4, 4, bias=True, dtype=torch.bfloat16)
            fp8_to_bf16.load_state_dict(
                {"weight": torch.eye(4).to(torch.float8_e4m3fn), "bias": torch.ones(4).to(torch.float8_e4m3fn)},
                assign=False,
            )
            fp16_to_fp8 = comfy.ops.disable_weight_init.Linear(4, 4, bias=False, dtype=torch.float8_e4m3fn)
            fp16_to_fp8.load_state_dict({"weight": torch.eye(4, dtype=torch.float16)}, assign=False)

            none_dtype_lin = comfy.ops.disable_weight_init.Linear(4, 4, bias=False, dtype=None)
            none_dtype_lin.load_state_dict({"weight": torch.eye(4, dtype=torch.float16)}, assign=False)

            fp32_sub = comfy.ops.disable_weight_init.Linear(4, 4, bias=False, dtype=torch.float32)
            fp32_sub.load_state_dict({"weight": torch.eye(4, dtype=torch.float32)}, assign=True)

            qt_tensor = comfy.quant_ops.QuantizedTensor.from_float(torch.ones((4, 4), dtype=torch.float32), "TensorCoreFP8Layout")

            class CastTestDiffusion(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lazy_linear = lazy_linear
                    self.fp8_to_bf16 = fp8_to_bf16
                    self.fp16_to_fp8 = fp16_to_fp8
                    self.none_dtype_lin = none_dtype_lin
                    self.fp32_sub = fp32_sub
                    self.u8_param = nn.Parameter(torch.ones((2, 2), dtype=torch.uint8), requires_grad=False)
                    self.u8_param_comfy_model_dtype = torch.float16
                    self.register_buffer("u8_buf", torch.ones((2, 2), dtype=torch.uint8))
                    self.u8_buf_comfy_model_dtype = torch.float16
                    self.fp8_param = nn.Parameter(torch.ones((2, 2), dtype=torch.float32).to(torch.float8_e4m3fn), requires_grad=False)
                    self.fp8_param_comfy_model_dtype = torch.float16
                    self.qt_param = nn.Parameter(qt_tensor, requires_grad=False)
                    self.qt_param_comfy_model_dtype = torch.float16

            cast_base = types.SimpleNamespace(
                diffusion_model=CastTestDiffusion(),
                get_dtype=lambda: torch.bfloat16,
            )
            with torch.inference_mode():
                unet_patcher.cast_to_archived_model_dtypes(cast_base)
            w_bf16_ref = fp8_to_bf16.weight
            w_fp8_ref = fp16_to_fp8.weight
            unet_patcher.cast_to_archived_model_dtypes(cast_base)

            cast_out = lazy_linear(torch.ones((1, 4), dtype=torch.float16))
            bf16_out = fp8_to_bf16(torch.ones((1, 4), dtype=torch.bfloat16))
            with torch.inference_mode(False), torch.enable_grad():
                grad_fwd_ok = (
                    not lazy_linear.weight.is_inference()
                    and not fp8_to_bf16.weight.is_inference()
                    and lazy_linear(torch.ones((1, 4), dtype=torch.float16)).dtype == torch.float16
                )
            cast_ok = (
                pre_cast_fp32
                and pre_cast_failed_mismatch
                and lazy_linear.weight.dtype == torch.float16
                and lazy_linear.bias.dtype == torch.float16
                and not lazy_linear.weight.requires_grad
                and not lazy_linear.bias.requires_grad
                and cast_out.dtype == torch.float16
                and fp8_to_bf16.weight.dtype == torch.bfloat16
                and fp8_to_bf16.bias.dtype == torch.bfloat16
                and fp8_to_bf16.weight is w_bf16_ref
                and bf16_out.dtype == torch.bfloat16
                and fp16_to_fp8.weight.dtype == torch.float8_e4m3fn
                and fp16_to_fp8.weight is w_fp8_ref
                and none_dtype_lin.weight.dtype == torch.float16
                and fp32_sub.weight.dtype == torch.float32
                and cast_base.diffusion_model.u8_param.dtype == torch.uint8
                and cast_base.diffusion_model.u8_buf.dtype == torch.uint8
                and cast_base.diffusion_model.fp8_param.dtype == torch.float16
                and not cast_base.diffusion_model.fp8_param.is_inference()
                and isinstance(cast_base.diffusion_model.qt_param, comfy.quant_ops.QuantizedTensor)
                and grad_fwd_ok
            )

            def make_lazy_fp16_base():
                b_lazy, p_lazy = make_toy_base_model()
                big_lin = comfy.ops.disable_weight_init.Linear(2048, 2048, bias=False, dtype=torch.float16)
                big_lin.load_state_dict({"weight": torch.zeros((2048, 2048), dtype=torch.float32)}, assign=True)
                b_lazy.diffusion_model.proj = big_lin
                b_lazy.requires_grad_(False)
                return b_lazy, p_lazy

            def lazy_factory(disable_dynamic=False):
                _, p_lazy = make_lazy_fp16_base()
                return p_lazy

            with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
                 mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
                b_dyn_lazy, _ = make_lazy_fp16_base()
                mp_dyn_lazy = comfy.model_patcher.ModelPatcherDynamic(b_dyn_lazy, torch.device("cpu"), torch.device("cpu"))
                mp_dyn_lazy.cached_patcher_init = (lazy_factory, ())
                root_lazy = unet_patcher.UnetPatcher.from_model_patcher(mp_dyn_lazy)
                c_lazy = root_lazy.clone()

            buf_lazy = io.StringIO()
            with torch.inference_mode(), contextlib.redirect_stdout(buf_lazy):
                del_lazy = c_lazy.get_non_dynamic_delegate()
            notice_lazy = buf_lazy.getvalue()
            expected_gib = del_lazy.model_size() / (1024 ** 3)
            with torch.inference_mode(False), torch.enable_grad():
                del_grad_ok = (
                    not del_lazy.model.diffusion_model.proj.weight.is_inference()
                    and del_lazy.model.diffusion_model.proj(torch.ones((1, 2048), dtype=torch.float16)).dtype == torch.float16
                )
            delegate_size_ok = (
                del_lazy.model.diffusion_model.proj.weight.dtype == torch.float16
                and del_lazy.model_size() == comfy.model_management.module_size(del_lazy.model)
                and (root_lazy.model_size() - del_lazy.model_size()) == 2048 * 2048 * 2
                and f"(~{expected_gib:.2f} GiB in RAM while hooked generations run)" in notice_lazy
                and "(~0.01 GiB in RAM while hooked generations run)" in notice_lazy
                and del_grad_ok
            )

            # compile_at_load=True in forge_loader.load_checkpoint and classic=True in role_loader.load_diffusion_model
            # cast lazy weights outside inference_mode even when called inside torch.inference_mode()
            def make_guess_fp16(sd, **kwargs):
                _, p_g = make_lazy_fp16_base()
                return (p_g, None, None, None)

            def make_role_fp16(sd, model_options=None, metadata=None, disable_dynamic=False):
                _, p_r = make_lazy_fp16_base()
                return p_r

            with mock.patch.object(forge_loader._comfy, "load_state_dict_guess_config", side_effect=make_guess_fp16), \
                 mock.patch.object(comfy.sd, "load_diffusion_model_state_dict", side_effect=make_role_fp16), \
                 mock.patch.object(forge_loader, "check_quant_formats"), \
                 mock.patch.object(role_loader, "gguf_state_dict", return_value=False):
                with torch.inference_mode():
                    ckpt_compiled_out = forge_loader.load_checkpoint(
                        {},
                        {},
                        {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
                        output_clip=False,
                        compile_at_load=True,
                    )
                    role_classic_mp = role_loader.load_diffusion_model(
                        {},
                        {},
                        "dummy_role.safetensors",
                        {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
                        classic=True,
                    )
            ckpt_w = ckpt_compiled_out[0].model.diffusion_model.proj.weight
            role_w = role_classic_mp.model.diffusion_model.proj.weight
            with torch.inference_mode(False), torch.enable_grad():
                compile_and_role_grad_ok = (
                    ckpt_w.dtype == torch.float16
                    and not ckpt_w.is_inference()
                    and ckpt_compiled_out[0].model_size() == comfy.model_management.module_size(ckpt_compiled_out[0].model)
                    and ckpt_compiled_out[0].model.diffusion_model.proj(torch.ones((1, 2048), dtype=torch.float16)).dtype == torch.float16
                    and role_w.dtype == torch.float16
                    and not role_w.is_inference()
                    and role_classic_mp.model_size() == comfy.model_management.module_size(role_classic_mp.model)
                    and role_classic_mp.model.diffusion_model.proj(torch.ones((1, 2048), dtype=torch.float16)).dtype == torch.float16
                )

        checks["cast_to_archived_model_dtypes casts lazy fp32/fp8 weights cleanly outside inference_mode across delegate, load_checkpoint, and role_loader"] = (
            cast_ok and delegate_size_ok and compile_and_role_grad_ok
        )

        # 15. DynamicUnetPatcher reused classic delegate starts from clean weights and unloads cleanly from child clone
        root_dirty = make_fresh_dynamic_root()
        orig_dirty_weight = root_dirty.model.diffusion_model.proj.weight.detach().clone()
        with mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            child_dirty = root_dirty.clone()
        with contextlib.redirect_stdout(io.StringIO()):
            d1 = child_dirty.get_non_dynamic_delegate()

        target_dict_b = comfy.hooks.create_target_dict(comfy.hooks.EnumWeightTarget.Model)
        hg_dirty = lora_hooks.build_lora_hook_group(lora_pos_path, strength_model=0.8, strength_clip=0.0)
        d1.register_all_hook_patches(hg_dirty, target_dict_b, d1.model_options)
        d1.apply_hooks(hg_dirty)
        mutated_before_reuse = not torch.equal(d1.model.diffusion_model.proj.weight, orig_dirty_weight)
        # Intentionally skip d1.cleanup() to simulate dirty/aborted prior state

        d2 = child_dirty.get_non_dynamic_delegate()
        restored_on_reuse = (
            torch.equal(d2.model.diffusion_model.proj.weight, orig_dirty_weight)
            and d2.hook_backup == {}
            and d2.current_hooks is None
        )

        fresh_root_b = make_fresh_dynamic_root()
        with mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            fresh_child_b = fresh_root_b.clone()
        with contextlib.redirect_stdout(io.StringIO()):
            d_fresh = fresh_child_b.get_non_dynamic_delegate()

        def run_end05_schedule_weights(delegate):
            hg_end05 = lora_hooks.build_lora_hook_group(
                lora_pos_path,
                strength_model=1.0,
                strength_clip=0.0,
                keyframes=lora_hooks.parse_lora_schedule(end=0.5, base_weight=0.8),
            )
            sample_sigmas = torch.tensor([14.0, 5.0, 1.0, 0.0])
            for h in hg_end05.hooks:
                h.hook_keyframe.initialize_timesteps(delegate.model)
            delegate.register_all_hook_patches(hg_end05, target_dict_b, delegate.model_options)
            m_opts = {"transformer_options": {"sample_sigmas": sample_sigmas}}
            delegate.prepare_hook_patches_current_keyframe(sample_sigmas[0:1], hg_end05, m_opts)
            delegate.apply_hooks(hg_end05)
            w_high = delegate.model.diffusion_model.proj.weight.detach().clone()
            delegate.prepare_hook_patches_current_keyframe(sample_sigmas[2:3], hg_end05, m_opts)
            delegate.apply_hooks(hg_end05)
            w_low = delegate.model.diffusion_model.proj.weight.detach().clone()
            return w_high, w_low

        w_d2_high, w_d2_low = run_end05_schedule_weights(d2)
        w_fresh_high, w_fresh_low = run_end05_schedule_weights(d_fresh)
        schedule_matches_fresh = (
            torch.equal(w_d2_high, w_fresh_high)
            and torch.equal(w_d2_low, w_fresh_low)
            and not torch.equal(w_d2_high, orig_dirty_weight)
            and torch.equal(w_d2_low, orig_dirty_weight)
        )

        forge_memory.unload_delegate_of(root_dirty)
        unloaded_cleanly = (
            root_dirty.non_dynamic_delegate_model is None
            and root_dirty._non_dynamic_root_patcher is None
            and child_dirty.non_dynamic_delegate_model is None
        )

        checks["DynamicUnetPatcher reused classic delegate starts from clean weights and unloads cleanly from child clone"] = (
            mutated_before_reuse and restored_on_reuse and schedule_matches_fresh and unloaded_cleanly
        )

        # 16. real resolve_cast_module_with_vbar cold vs warm alignment and guards
        import comfy.memory_management
        import comfy.ops
        import comfy.quant_ops
        import comfy.weight_adapter.lora
        from modules import sd_text_encoder
        from modules_forge import forge_clip, forge_loader, role_loader

        def make_vbar_linear(vbar_dtype, with_bias=True, with_v=True, with_lowvram=True, mixed=False):
            torch.manual_seed(7)
            base_w = (torch.randn(4, 4, dtype=torch.float32) * 0.3713).to(vbar_dtype)
            base_b = (torch.randn(4, dtype=torch.float32) * 0.2197).to(vbar_dtype) if with_bias else None
            lora_up = torch.randn(4, 2, dtype=torch.float32) * 0.1371
            lora_down = torch.randn(2, 4, dtype=torch.float32) * 0.1937
            adapter = comfy.weight_adapter.lora.LoRAAdapter(
                {"up", "down"},
                (lora_up, lora_down, 2.0, None, None, None),
            )
            patches = {"weight": [(0.8, adapter, 1.0, None, None)]}
            if with_bias:
                patches["bias"] = [(0.8, (torch.tensor([0.00137, -0.00291, 0.00413, -0.00073], dtype=torch.float32),), 1.0, None, None)]

            if mixed:
                ops_cls = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16)
                mod = ops_cls.Linear(4, 4, bias=with_bias, dtype=vbar_dtype)
                mod.weight = nn.Parameter(base_w, requires_grad=False)
                mod.weight_comfy_model_dtype = vbar_dtype
                if with_bias:
                    mod.bias = nn.Parameter(base_b, requires_grad=False)
                    mod.bias_comfy_model_dtype = vbar_dtype
            else:
                with mock.patch.object(comfy.memory_management, "aimdo_enabled", True):
                    mod = comfy.ops.disable_weight_init.Linear(4, 4, bias=with_bias, dtype=vbar_dtype)
                    sd = {"weight": base_w}
                    if with_bias:
                        sd["bias"] = base_b
                    mod.load_state_dict(sd, assign=True)

            mod.seed_key = "vbar_test_layer"
            mod.weight_function = []
            mod.bias_function = []
            if with_v:
                mod._v = object()
            if with_lowvram:
                mod.weight_lowvram_function = comfy.model_patcher.LowVramPatch("weight", patches)
                if with_bias:
                    mod.bias_lowvram_function = comfy.model_patcher.LowVramPatch("bias", patches)
            else:
                mod.weight_lowvram_function = None
                if with_bias:
                    mod.bias_lowvram_function = None

            cast_geom = comfy.memory_management.tensors_to_geometries([mod.weight, mod.bias])
            xfer_dest = torch.empty((comfy.memory_management.vram_aligned_size(cast_geom),), dtype=torch.uint8, device="cpu")
            for src, dst in zip([mod.weight, mod.bias], comfy.memory_management.interpret_gathered_like(cast_geom, xfer_dest)):
                if dst is not None and src is not None:
                    dst.copy_(src)
            mod._prefetch = {
                "resident": False,
                "signature": "sig1",
                "needs_cast": False,
                "xfer_dest": xfer_dest,
                "cast_dest": None,
                "cast_geometry": cast_geom,
            }
            return mod, patches

        def run_cold_and_warm(vbar_dtype, apply_fix, signature="sig1"):
            mod, patches = make_vbar_linear(vbar_dtype, with_bias=True)
            mod._prefetch["signature"] = signature
            holder = nn.Module()
            holder.linear = mod
            with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
                 mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
                patcher = comfy.model_patcher.ModelPatcherDynamic(holder, torch.device("cpu"), torch.device("cpu"))
            patcher.patches = dict(patches)
            if apply_fix:
                clip_obj = types.SimpleNamespace(patcher=patcher)
                forge_clip.install_dynamic_vbar_rounding(clip_obj)
                for cb in patcher.get_all_callbacks(comfy.model_patcher.CallbacksMP.ON_LOAD):
                    cb(patcher, torch.device("cpu"), 0, False, False)
            w_cold, b_cold = comfy.ops.resolve_cast_module_with_vbar(
                mod, torch.float32, torch.device("cpu"), torch.float32, torch.float32, False
            )
            w_warm, b_warm = comfy.ops.resolve_cast_module_with_vbar(
                mod, torch.float32, torch.device("cpu"), torch.float32, torch.float32, False
            )
            return mod, w_cold, b_cold, w_warm, b_warm

        mod_raw_fp16, w_cold_raw, b_cold_raw, w_warm_raw, b_warm_raw = run_cold_and_warm(torch.float16, False)
        mod_fix_fp16, w_cold_fp16, b_cold_fp16, w_warm_fp16, b_warm_fp16 = run_cold_and_warm(torch.float16, True)
        mod_fix_bf16, w_cold_bf16, b_cold_bf16, w_warm_bf16, b_warm_bf16 = run_cold_and_warm(torch.bfloat16, True)
        mod_raw_fp8, w_cold_fp8_raw, b_cold_fp8_raw, w_warm_fp8_raw, b_warm_fp8_raw = run_cold_and_warm(torch.float8_e4m3fn, False)
        mod_fix_fp8, w_cold_fp8, b_cold_fp8, w_warm_fp8, b_warm_fp8 = run_cold_and_warm(torch.float8_e4m3fn, True)
        mod_oom_fp8, w_oom_fp8, b_oom_fp8, _, _ = run_cold_and_warm(torch.float8_e4m3fn, True, signature=None)
        mod_fix_e5m2, w_cold_e5m2, b_cold_e5m2, w_warm_e5m2, b_warm_e5m2 = run_cold_and_warm(torch.float8_e5m2, True)
        mod_oom_e5m2, w_oom_e5m2, b_oom_e5m2, _, _ = run_cold_and_warm(torch.float8_e5m2, True, signature=None)

        # Guards: non-dynamic, empty patches, missing _v, missing _lowvram_function (e.g. T5 in composite TE), fp32, QuantizedTensor, MixedPrecisionOp, emulated QuantizedTensor (normal, OOM with stale _v_weight, weight_wrapper_patches), needs_cast
        g_static_mod, g_patches = make_vbar_linear(torch.float16, with_bias=False)
        g_static_holder = nn.Module()
        g_static_holder.linear = g_static_mod
        g_static_patcher = comfy.model_patcher.ModelPatcher(g_static_holder, torch.device("cpu"), torch.device("cpu"))
        g_static_patcher.patches = dict(g_patches)
        forge_clip._apply_vbar_lora_rounding(g_static_patcher)

        g_empty_mod, _ = make_vbar_linear(torch.float16, with_bias=False)
        g_empty_holder = nn.Module()
        g_empty_holder.linear = g_empty_mod
        with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
             mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            g_empty_patcher = comfy.model_patcher.ModelPatcherDynamic(g_empty_holder, torch.device("cpu"), torch.device("cpu"))
        g_empty_patcher.patches = {}
        forge_clip._apply_vbar_lora_rounding(g_empty_patcher)

        def make_qt_emulated_mod(signature="sig_emu", pre_fns=None, stale_v=False):
            m_emu, _ = make_vbar_linear(torch.bfloat16, with_bias=False, mixed=True)
            qt_emu_w = comfy.quant_ops.QuantizedTensor.from_float(
                torch.linspace(-0.4, 0.4, 16, dtype=torch.bfloat16).reshape(4, 4), "TensorCoreFP8Layout"
            )
            m_emu.weight = nn.Parameter(qt_emu_w, requires_grad=False)
            m_emu._full_precision_mm = True
            if pre_fns is not None:
                m_emu.weight_function = list(pre_fns)
            emu_cg = comfy.memory_management.tensors_to_geometries([m_emu.weight, None])
            emu_xd = torch.empty((comfy.memory_management.vram_aligned_size(emu_cg),), dtype=torch.uint8, device="cpu")
            for src, dst in zip([m_emu.weight, None], comfy.memory_management.interpret_gathered_like(emu_cg, emu_xd)):
                if dst is not None and src is not None:
                    dst.copy_(src)
            m_emu._prefetch = {
                "resident": False,
                "signature": signature,
                "needs_cast": False,
                "xfer_dest": emu_xd,
                "cast_dest": None,
                "cast_geometry": emu_cg,
            }
            if stale_v:
                m_emu._v_weight = comfy.quant_ops.QuantizedTensor.from_float(
                    torch.full((4, 4), 0.75, dtype=torch.bfloat16), "TensorCoreFP8Layout"
                )
            return m_emu

        g_composite = nn.Module()
        g_composite.no_v, _ = make_vbar_linear(torch.float16, with_bias=False, with_v=False)
        g_composite.t5_unpatched, _ = make_vbar_linear(torch.float16, with_bias=False, with_lowvram=False)
        g_composite.fp32_mod, _ = make_vbar_linear(torch.float32, with_bias=False)
        g_composite.qt_mod, _ = make_vbar_linear(torch.float16, with_bias=False)
        qt_guard_w = comfy.quant_ops.QuantizedTensor.from_float(torch.ones((4, 4), dtype=torch.float32), "TensorCoreFP8Layout")
        g_composite.qt_mod.weight = nn.Parameter(qt_guard_w, requires_grad=False)
        g_composite.qt_emulated_mod = make_qt_emulated_mod(signature="sig_emu")
        g_composite.qt_emulated_oom = make_qt_emulated_mod(signature=None, stale_v=True)
        g_composite.qt_emulated_wrap = make_qt_emulated_mod(signature="sig_emu", pre_fns=[lambda w: w * 2.0])
        g_composite.mixed_mod, _ = make_vbar_linear(torch.float8_e4m3fn, with_bias=False, mixed=True)
        g_composite.mixed_mod.weight = nn.Parameter(qt_guard_w, requires_grad=False)
        g_composite.mixed_bf16_mod, _ = make_vbar_linear(torch.bfloat16, with_bias=False, mixed=True)

        # needs_cast=True: fp32 weight in RAM with _model_dtype=float16 and weight_comfy_model_dtype=float16 (SD1.5 style)
        nc_mod, _ = make_vbar_linear(torch.float32, with_bias=False)
        nc_w = nc_mod.weight.detach().clone()
        nc_w._model_dtype = torch.float16
        nc_mod.weight = nn.Parameter(nc_w, requires_grad=False)
        nc_mod.weight_comfy_model_dtype = torch.float16
        nc_src_geom = comfy.memory_management.tensors_to_geometries([nc_mod.weight, None], dtype=torch.float32)
        nc_cast_geom = comfy.memory_management.tensors_to_geometries([nc_mod.weight, None])
        nc_xd = torch.empty((comfy.memory_management.vram_aligned_size(nc_src_geom),), dtype=torch.uint8, device="cpu")
        for src, dst in zip([nc_mod.weight, None], comfy.memory_management.interpret_gathered_like(nc_src_geom, nc_xd)):
            if dst is not None and src is not None:
                dst.copy_(src)
        nc_cd = torch.empty((comfy.memory_management.vram_aligned_size(nc_cast_geom),), dtype=torch.uint8, device="cpu")
        nc_mod._prefetch = {
            "resident": False,
            "signature": "sig_nc",
            "needs_cast": True,
            "xfer_dest": nc_xd,
            "cast_dest": nc_cd,
            "cast_geometry": nc_cast_geom,
        }
        g_composite.needs_cast_mod = nc_mod

        with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
             mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            g_comp_patcher = comfy.model_patcher.ModelPatcherDynamic(g_composite, torch.device("cpu"), torch.device("cpu"))
        g_comp_patcher.patches = dict(g_patches)
        # applied twice, like install on a loaded clip followed by its ON_LOAD callback
        forge_clip._apply_vbar_lora_rounding(g_comp_patcher)
        forge_clip._apply_vbar_lora_rounding(g_comp_patcher)

        w_cold_emu, _ = comfy.ops.resolve_cast_module_with_vbar(
            g_composite.qt_emulated_mod, torch.bfloat16, torch.device("cpu"), torch.bfloat16, torch.bfloat16, False
        )
        w_warm_emu, _ = comfy.ops.resolve_cast_module_with_vbar(
            g_composite.qt_emulated_mod, torch.bfloat16, torch.device("cpu"), torch.bfloat16, torch.bfloat16, False
        )
        w_oom_emu, _ = comfy.ops.resolve_cast_module_with_vbar(
            g_composite.qt_emulated_oom, torch.bfloat16, torch.device("cpu"), torch.bfloat16, torch.bfloat16, False
        )
        w_cold_wrap, _ = comfy.ops.resolve_cast_module_with_vbar(
            g_composite.qt_emulated_wrap, torch.bfloat16, torch.device("cpu"), torch.bfloat16, torch.bfloat16, False
        )
        w_warm_wrap, _ = comfy.ops.resolve_cast_module_with_vbar(
            g_composite.qt_emulated_wrap, torch.bfloat16, torch.device("cpu"), torch.bfloat16, torch.bfloat16, False
        )
        w_cold_nc, _ = comfy.ops.resolve_cast_module_with_vbar(
            g_composite.needs_cast_mod, torch.float32, torch.device("cpu"), torch.float32, torch.float32, False
        )
        w_warm_nc, _ = comfy.ops.resolve_cast_module_with_vbar(
            g_composite.needs_cast_mod, torch.float32, torch.device("cpu"), torch.float32, torch.float32, False
        )

        # install rounds an already loaded dynamic clip right away, without waiting for the next ON_LOAD
        imm_mod, imm_patches = make_vbar_linear(torch.float16, with_bias=False)
        imm_holder = nn.Module()
        imm_holder.linear = imm_mod
        with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
             mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            imm_patcher = comfy.model_patcher.ModelPatcherDynamic(imm_holder, torch.device("cpu"), torch.device("cpu"))
        imm_patcher.patches = dict(imm_patches)
        forge_clip.install_dynamic_vbar_rounding(types.SimpleNamespace(patcher=imm_patcher))
        immediate_ok = isinstance(imm_mod.weight_lowvram_function, forge_clip._RoundedLowVramPatch)

        # weakref without reference cycles (checked without calling gc.collect())
        cyc_holder = nn.Module()
        cyc_fp8, _ = make_vbar_linear(torch.float8_e4m3fn, with_bias=False)
        cyc_qt = make_qt_emulated_mod(signature="sig_cyc")
        cyc_holder.fp8 = cyc_fp8
        cyc_holder.qt = cyc_qt
        with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
             mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
            cyc_patcher = comfy.model_patcher.ModelPatcherDynamic(cyc_holder, torch.device("cpu"), torch.device("cpu"))
        cyc_patcher.patches = dict(g_patches)
        forge_clip._apply_vbar_lora_rounding(cyc_patcher)
        ref_fp8 = weakref.ref(cyc_fp8)
        ref_qt = weakref.ref(cyc_qt)
        del cyc_holder, cyc_fp8, cyc_qt, cyc_patcher
        no_ref_cycles_ok = ref_fp8() is None and ref_qt() is None

        guards_ok = (
            type(g_static_mod.weight_lowvram_function) is comfy.model_patcher.LowVramPatch
            and g_static_mod.weight_function == []
            and type(g_empty_mod.weight_lowvram_function) is comfy.model_patcher.LowVramPatch
            and g_empty_mod.weight_function == []
            and type(g_composite.no_v.weight_lowvram_function) is comfy.model_patcher.LowVramPatch
            and g_composite.no_v.weight_function == []
            and g_composite.t5_unpatched.weight_lowvram_function is None
            and g_composite.t5_unpatched.weight_function == []
            and type(g_composite.fp32_mod.weight_lowvram_function) is comfy.model_patcher.LowVramPatch
            and g_composite.fp32_mod.weight_function == []
            and type(g_composite.qt_mod.weight_lowvram_function) is comfy.model_patcher.LowVramPatch
            and g_composite.qt_mod.weight_function == []
            and any(getattr(fn, "_is_vbar_sync_fn", False) for fn in g_composite.qt_emulated_mod.weight_function)
            and len(g_composite.qt_emulated_mod.weight_function) == 1
            and len(g_composite.qt_emulated_oom.weight_function) == 1
            and torch.equal(w_cold_emu, w_warm_emu)
            and torch.equal(w_oom_emu, w_warm_emu)
            and len(g_composite.qt_emulated_wrap.weight_function) == 2
            and getattr(g_composite.qt_emulated_wrap.weight_function[0], "_is_vbar_sync_fn", False)
            and torch.equal(w_cold_wrap, w_warm_wrap)
            and torch.equal(w_cold_wrap, w_warm_emu * 2.0)
            and isinstance(g_composite.needs_cast_mod.weight_lowvram_function, forge_clip._RoundedLowVramPatch)
            and g_composite.needs_cast_mod.weight_function == []
            and torch.equal(w_cold_nc, w_warm_nc)
            and type(g_composite.mixed_mod.weight_lowvram_function) is comfy.model_patcher.LowVramPatch
            and g_composite.mixed_mod.weight_function == []
            and isinstance(g_composite.mixed_bf16_mod.weight_lowvram_function, forge_clip._RoundedLowVramPatch)
            and g_composite.mixed_bf16_mod.weight_function == []
            and no_ref_cycles_ok
            and immediate_ok
        )

        # 4 registration points: ForgeSD (init + setter + None), CheckpointTextEncoder (_load_standalone_clip & _load_clip_from_checkpoint), move_clip_to_gpu, role_loader.load_text_encoders
        def make_cb_clip():
            p_cb = comfy.model_patcher.ModelPatcher(nn.Module(), torch.device("cpu"), torch.device("cpu"))
            return types.SimpleNamespace(patcher=p_cb)

        def has_vbar_cb(clip_obj):
            cbs = clip_obj.patcher.callbacks.get(comfy.model_patcher.CallbacksMP.ON_LOAD, {}).get("vbar_lora_round", ())
            return forge_clip._apply_vbar_lora_rounding in cbs

        clip_fsd_init = make_cb_clip()
        clip_fsd_set = make_cb_clip()
        fsd = forge_loader.ForgeSD(None, clip_fsd_init, None, None)
        fsd_init_ok = has_vbar_cb(clip_fsd_init) and ("_clip" in vars(fsd))
        fsd.clip = clip_fsd_set
        fsd_set_ok = has_vbar_cb(clip_fsd_set) and (vars(fsd)["_clip"] is clip_fsd_set)

        clip_global_none = make_cb_clip()
        fake_sd_global_none = types.SimpleNamespace(forge_objects=types.SimpleNamespace(clip=clip_global_none))
        with mock.patch.object(forge_clip.sd_models.model_data, "sd_model", fake_sd_global_none):
            fsd_none = forge_loader.ForgeSD(None, None, None, None)
            fsd_none.clip = None
        fsd_none_ok = not has_vbar_cb(clip_global_none)

        clip_standalone = make_cb_clip()
        te_info_stub = sd_text_encoder.TextEncoderInfo(filename="dummy_te.safetensors", title="dummy", model_name="dummy")
        te_standalone = sd_text_encoder.CheckpointTextEncoder(te_info_stub)
        with mock.patch.object(sd_text_encoder.comfy.sd, "load_clip", return_value=clip_standalone):
            te_standalone._load_standalone_clip(["dummy_te.safetensors"], sd_text_encoder.Timer())
        standalone_reg_ok = has_vbar_cb(clip_standalone)

        clip_from_ckpt = make_cb_clip()
        clip_from_ckpt.load_sd = lambda sd, full_model=True: ([], [])
        fake_mc = types.SimpleNamespace(
            clip_target=lambda state_dict=None: object(),
            process_clip_state_dict=lambda sd: {"w": torch.zeros(1)},
        )
        te_ckpt = sd_text_encoder.CheckpointTextEncoder(te_info_stub)
        with mock.patch.object(sd_text_encoder.comfy.utils, "load_torch_file", return_value=({}, {})), \
             mock.patch.object(sd_text_encoder.comfy.model_detection, "unet_prefix_from_state_dict", return_value=""), \
             mock.patch.object(sd_text_encoder.comfy.model_detection, "model_config_from_unet", return_value=fake_mc), \
             mock.patch.object(sd_text_encoder, "CLIP", return_value=clip_from_ckpt):
            te_ckpt._load_clip_from_checkpoint()
        ckpt_reg_ok = has_vbar_cb(clip_from_ckpt)

        clip_move = make_cb_clip()
        fake_sd_move = types.SimpleNamespace(forge_objects=types.SimpleNamespace(clip=clip_move))
        with mock.patch.object(forge_clip.sd_models.model_data, "sd_model", fake_sd_move), \
             mock.patch.object(forge_clip.model_management, "load_model_gpu", lambda *a, **kw: None):
            forge_clip.move_clip_to_gpu()
        move_reg_ok = has_vbar_cb(clip_move)

        clip_role = make_cb_clip()
        clip_role.cond_stage_model = nn.Module()
        fake_role_family = types.SimpleNamespace(label="FakeRole", name="fake_role", clip_type="STABLE_DIFFUSION", te_expected=None)
        with mock.patch.object(role_loader, "reject", lambda *a: None), \
             mock.patch.object(role_loader.comfy.utils, "load_torch_file", return_value=({"w": torch.zeros(1)}, {})), \
             mock.patch.object(role_loader.comfy.utils, "convert_old_quants", side_effect=lambda sd, **kw: (sd, {})), \
             mock.patch.object(role_loader.comfy.sd, "load_text_encoder_state_dicts", return_value=clip_role):
            role_loader.load_text_encoders(["dummy_role_te.safetensors"], fake_role_family)
        role_reg_ok = has_vbar_cb(clip_role)
        clone_reg_ok = forge_clip._apply_vbar_lora_rounding in clip_role.patcher.clone().callbacks.get(
            comfy.model_patcher.CallbacksMP.ON_LOAD, {}
        ).get("vbar_lora_round", ())

        checks["real resolve_cast_module_with_vbar cold vs warm alignment and guards"] = (
            not torch.equal(w_cold_raw, w_warm_raw)
            and not torch.equal(b_cold_raw, b_warm_raw)
            and mod_fix_fp16.weight_function == []
            and mod_fix_fp16.bias_function == []
            and torch.equal(w_cold_fp16, w_warm_fp16)
            and torch.equal(b_cold_fp16, b_warm_fp16)
            and torch.equal(w_cold_fp16, w_warm_raw)
            and torch.equal(b_cold_fp16, b_warm_raw)
            and mod_fix_bf16.weight_function == []
            and mod_fix_bf16.bias_function == []
            and torch.equal(w_cold_bf16, w_warm_bf16)
            and torch.equal(b_cold_bf16, b_warm_bf16)
            and not torch.equal(w_cold_fp8_raw, w_warm_fp8_raw)
            and mod_fix_fp8.weight_function == []
            and mod_fix_fp8.bias_function == []
            and torch.equal(w_cold_fp8, w_warm_fp8)
            and torch.equal(b_cold_fp8, b_warm_fp8)
            and torch.equal(w_cold_fp8, w_warm_fp8_raw)
            and torch.equal(b_cold_fp8, b_warm_fp8_raw)
            and torch.equal(w_oom_fp8, w_warm_fp8)
            and torch.equal(b_oom_fp8, b_warm_fp8)
            and mod_fix_e5m2.weight_function == []
            and mod_fix_e5m2.bias_function == []
            and torch.equal(w_cold_e5m2, w_warm_e5m2)
            and torch.equal(b_cold_e5m2, b_warm_e5m2)
            and torch.equal(w_oom_e5m2, w_warm_e5m2)
            and torch.equal(b_oom_e5m2, b_warm_e5m2)
            and guards_ok
            and fsd_init_ok
            and fsd_set_ok
            and fsd_none_ok
            and standalone_reg_ok
            and ckpt_reg_ok
            and move_reg_ok
            and role_reg_ok
            and clone_reg_ok
        )

        # 17. dynamic TE VBAR history independence across S0, S1 hires flip, S2 eviction, S3 hires ckpt, and native routes
        from modules import processing
        from modules_forge import families, native_pipeline, prompt_route

        def make_dynamic_vbar_te(seed=11, with_callback=True, ckpt_info="fake_vbar_ckpt"):
            torch.manual_seed(seed)
            base_w = (torch.randn(4, 4, dtype=torch.float32) * 0.4137).to(torch.float16)
            lora_x_up = torch.randn(4, 2, dtype=torch.float32) * 0.1731
            lora_x_down = torch.randn(2, 4, dtype=torch.float32) * 0.1493
            lora_y_up = torch.randn(4, 2, dtype=torch.float32) * 0.1191
            lora_y_down = torch.randn(2, 4, dtype=torch.float32) * 0.1877

            class DynamicVbarTE:
                def __init__(self):
                    self.sd_checkpoint_info = ckpt_info
                    self.cond_stage_model = object()
                    self.current_lora_hash = ""
                    self.with_callback = with_callback
                    self.family = families.Family(
                        name="Fake",
                        texts=[],
                        sizes=[],
                        latent_channels=4,
                        spacial_downscale_ratio=8,
                        sampling_mode="native",
                        kind="image",
                        label="Fake",
                    )
                    self.clip = types.SimpleNamespace(
                        patcher=self._new_patcher({}, "base"),
                        tokenize=lambda text: text,
                        encode_from_tokens_scheduled=lambda tok: [[self.encode_text(tok), {}]],
                    )
                    self.forge_objects = types.SimpleNamespace(clip=self.clip)
                    self.forge_objects_original = types.SimpleNamespace(clip=self.clip)
                    self.forge_objects_after_applying_lora = types.SimpleNamespace(clip=self.clip)
                    self._last_loaded_uuid = None

                def _new_linear(self):
                    with mock.patch.object(comfy.memory_management, "aimdo_enabled", True):
                        lin = comfy.ops.disable_weight_init.Linear(4, 4, bias=False, dtype=torch.float16)
                        lin.load_state_dict({"weight": base_w.clone()}, assign=True)
                    lin.seed_key = f"te_{ckpt_info}"
                    lin.weight_function = []
                    lin.bias_function = []
                    return lin

                def _new_patcher(self, patches, tag):
                    holder = nn.Module()
                    holder.linear = self._new_linear()
                    with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()), \
                         mock.patch.object(comfy.model_management, "is_device_cpu", return_value=False):
                        mp = comfy.model_patcher.ModelPatcherDynamic(holder, torch.device("cpu"), torch.device("cpu"))
                    mp.patches = dict(patches)
                    mp.patches_uuid = uuid.uuid5(uuid.NAMESPACE_OID, f"{ckpt_info}:{tag}")
                    if self.with_callback:
                        forge_clip.install_dynamic_vbar_rounding(types.SimpleNamespace(patcher=mp))
                    return mp

                def _load_dirty(self, patcher):
                    lin = patcher.model.linear
                    lin._v = object()
                    lin._v_signature = None
                    lin._v_weight = None
                    lin.weight_function = []
                    lin.weight_lowvram_function = comfy.model_patcher.LowVramPatch("weight", patcher.patches) if patcher.patches else None
                    cast_geom = comfy.memory_management.tensors_to_geometries([lin.weight, None])
                    xfer_dest = torch.empty((comfy.memory_management.vram_aligned_size(cast_geom),), dtype=torch.uint8, device="cpu")
                    for src, dst in zip([lin.weight, None], comfy.memory_management.interpret_gathered_like(cast_geom, xfer_dest)):
                        if dst is not None and src is not None:
                            dst.copy_(src)
                    lin._prefetch = {
                        "resident": False,
                        "signature": str(patcher.patches_uuid),
                        "needs_cast": False,
                        "xfer_dest": xfer_dest,
                        "cast_dest": None,
                        "cast_geometry": cast_geom,
                    }
                    for cb in patcher.get_all_callbacks(comfy.model_patcher.CallbacksMP.ON_LOAD):
                        cb(patcher, torch.device("cpu"), 0, False, False)
                    self._last_loaded_uuid = patcher.patches_uuid

                def set_lora(self, lora_hash, spec=None):
                    if self.current_lora_hash == lora_hash and self.clip.patcher is not None:
                        return
                    self.current_lora_hash = lora_hash
                    patches = {}
                    if spec == "X:0.8":
                        patches = {
                            "weight": [(0.8, comfy.weight_adapter.lora.LoRAAdapter({"u", "d"}, (lora_x_up, lora_x_down, 2.0, None, None, None)), 1.0, None, None)]
                        }
                    elif spec == "Y:0.5":
                        patches = {
                            "weight": [(0.5, comfy.weight_adapter.lora.LoRAAdapter({"u", "d"}, (lora_y_up, lora_y_down, 2.0, None, None, None)), 1.0, None, None)]
                        }
                    new_patcher = self._new_patcher(patches, lora_hash)
                    self.clip.patcher = new_patcher
                    self._load_dirty(new_patcher)

                def unload(self):
                    lin = self.clip.patcher.model.linear
                    lin._v_signature = None
                    lin._v_weight = None
                    lin._prefetch["resident"] = False
                    self._last_loaded_uuid = None

                def encode_text(self, text):
                    if self._last_loaded_uuid != self.clip.patcher.patches_uuid:
                        self._load_dirty(self.clip.patcher)
                    w, _ = comfy.ops.resolve_cast_module_with_vbar(
                        self.clip.patcher.model.linear,
                        torch.float32,
                        torch.device("cpu"),
                        torch.float32,
                        torch.float32,
                        False,
                    )
                    base_val = 0.13719 + (sum(ord(ch) * (idx + 1) for idx, ch in enumerate(text)) % 97) * 0.00173
                    x = torch.arange(77 * 4, dtype=torch.float32).reshape(77, 4) * 0.00113 + base_val
                    return x @ w.t()

                def get_learned_conditioning(self, texts):
                    return torch.stack([self.encode_text(t) for t in texts])

            return DynamicVbarTE()

        def run_vbar_cond_step(te, prompt_text, negative_text, lora_hash, spec=None, is_hr_pass=False):
            clean_prompts, parsed_extra = extra_networks.parse_prompts([prompt_text])
            te.set_lora(lora_hash, spec=spec)
            p = processing.StableDiffusionProcessingTxt2Img(
                sd_model=te,
                prompt=clean_prompts[0],
                negative_prompt=negative_text,
                steps=20,
                width=512,
                height=512,
                sampler_name="Euler",
            )
            p.prompts = list(clean_prompts)
            p.negative_prompts = [negative_text]
            p.extra_network_data = parsed_extra
            if is_hr_pass:
                p.is_hr_pass = True
                p.enable_hr = True
                p.firstpass_steps = 20
                p.hr_c = None
                p.hr_prompts = list(clean_prompts)
                p.hr_negative_prompts = [negative_text]
                p.hr_extra_network_data = parsed_extra
                p.hr_upscale_to_x = 1024
                p.hr_upscale_to_y = 1024
            with mock.patch.object(sd_models.model_data, "sd_model", te), \
                 mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True):
                if is_hr_pass:
                    p.calculate_hr_conds()
                else:
                    p.setup_conds()
            if is_hr_pass:
                return p.hr_uc[0][0].cond.clone(), p.hr_c.batch[0][0].schedules[0].cond.clone()
            return p.uc[0][0].cond.clone(), p.c.batch[0][0].schedules[0].cond.clone()

        saved_c_16 = list(processing.StableDiffusionProcessing.cached_c)
        saved_uc_16 = list(processing.StableDiffusionProcessing.cached_uc)
        saved_hr_c_16 = list(processing.StableDiffusionProcessingTxt2Img.cached_hr_c)
        saved_hr_uc_16 = list(processing.StableDiffusionProcessingTxt2Img.cached_hr_uc)
        try:
            with mock.patch.dict(
                shared.opts.data,
                {
                    "persistent_cond_cache": True,
                    "use_old_scheduling": False,
                    "dynamic_clip_skip_enabled": False,
                    "CLIP_stop_at_last_layers": 1,
                },
            ):
                # S0: base -> <lora:X:0.8> -> <lora:X:0.8:start=0.5> -> <lora:X:0.8:end=0.5> == fresh end=0.5
                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                te_s0_hist = make_dynamic_vbar_te(with_callback=True)
                run_vbar_cond_step(te_s0_hist, "a dog", "lowres", "base", None)
                run_vbar_cond_step(te_s0_hist, "a dog <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8")
                run_vbar_cond_step(te_s0_hist, "a dog <lora:X:0.8:start=0.5>", "lowres", "hooked:X:0.8", "X:0.8")
                uc_s0_hist, c_s0_hist = run_vbar_cond_step(te_s0_hist, "a dog <lora:X:0.8:end=0.5>", "lowres", "hooked:X:0.8", "X:0.8")

                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                te_s0_direct = make_dynamic_vbar_te(with_callback=True)
                run_vbar_cond_step(te_s0_direct, "a dog", "lowres", "base", None)
                uc_s0_direct, c_s0_direct = run_vbar_cond_step(te_s0_direct, "a dog <lora:X:0.8:end=0.5>", "lowres", "hooked:X:0.8", "X:0.8")

                # Red-to-green: without callback, S0 diverges
                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                te_s0_nofix_h = make_dynamic_vbar_te(with_callback=False)
                run_vbar_cond_step(te_s0_nofix_h, "a dog", "lowres", "base", None)
                run_vbar_cond_step(te_s0_nofix_h, "a dog <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8")
                run_vbar_cond_step(te_s0_nofix_h, "a dog <lora:X:0.8:start=0.5>", "lowres", "hooked:X:0.8", "X:0.8")
                uc_nofix_h, _ = run_vbar_cond_step(te_s0_nofix_h, "a dog <lora:X:0.8:end=0.5>", "lowres", "hooked:X:0.8", "X:0.8")

                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                te_s0_nofix_d = make_dynamic_vbar_te(with_callback=False)
                run_vbar_cond_step(te_s0_nofix_d, "a dog", "lowres", "base", None)
                uc_nofix_d, _ = run_vbar_cond_step(te_s0_nofix_d, "a dog <lora:X:0.8:end=0.5>", "lowres", "hooked:X:0.8", "X:0.8")
                s0_red_to_green = not torch.equal(uc_nofix_h, uc_nofix_d)

                # Clean reference for ("a cat <lora:X:0.8>", "lowres")
                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                te_clean_cat = make_dynamic_vbar_te(with_callback=True)
                uc_clean_cat, c_clean_cat = run_vbar_cond_step(te_clean_cat, "a cat <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8")

                # S1 (hires flip): Gen A X:0.8 -> hires Y:0.5 -> Gen B X:0.8 with uc HIT ("lowres") & c MISS ("a cat")
                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                processing.StableDiffusionProcessingTxt2Img.cached_hr_c[:] = [None, None]
                processing.StableDiffusionProcessingTxt2Img.cached_hr_uc[:] = [None, None]
                te_s1 = make_dynamic_vbar_te(with_callback=True)
                run_vbar_cond_step(te_s1, "a dog <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8")
                run_vbar_cond_step(te_s1, "a dog <lora:Y:0.5>", "lowres", "static:Y:0.5", "Y:0.5", is_hr_pass=True)
                uc_s1, c_s1 = run_vbar_cond_step(te_s1, "a cat <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8")

                # S2 (eviction / unload + repeated reload of SAME patcher): Gen A -> te.unload() -> Gen B with uc HIT ("lowres") & c MISS ("a cat")
                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                te_s2 = make_dynamic_vbar_te(with_callback=True)
                run_vbar_cond_step(te_s2, "a dog <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8")
                te_s2.unload()
                uc_s2, c_s2 = run_vbar_cond_step(te_s2, "a cat <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8")

                # S3 (hires ckpt switch): warm model B with "blurry" -> run model B ("a cat", "lowres") vs fresh model B
                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                processing.StableDiffusionProcessingTxt2Img.cached_hr_c[:] = [None, None]
                processing.StableDiffusionProcessingTxt2Img.cached_hr_uc[:] = [None, None]
                te_s3_warm = make_dynamic_vbar_te(seed=29, with_callback=True, ckpt_info="fake_hr_ckpt_B")
                run_vbar_cond_step(te_s3_warm, "a dog <lora:X:0.8>", "blurry", "static:X:0.8", "X:0.8", is_hr_pass=True)
                uc_s3, c_s3 = run_vbar_cond_step(te_s3_warm, "a cat <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8", is_hr_pass=True)

                processing.StableDiffusionProcessing.cached_c[:] = [None, None]
                processing.StableDiffusionProcessing.cached_uc[:] = [None, None]
                processing.StableDiffusionProcessingTxt2Img.cached_hr_c[:] = [None, None]
                processing.StableDiffusionProcessingTxt2Img.cached_hr_uc[:] = [None, None]
                te_s3_fresh = make_dynamic_vbar_te(seed=29, with_callback=True, ckpt_info="fake_hr_ckpt_B")
                uc_s3_fresh, c_s3_fresh = run_vbar_cond_step(te_s3_fresh, "a cat <lora:X:0.8>", "lowres", "static:X:0.8", "X:0.8", is_hr_pass=True)

                # S4 (native routes): positive before negative, cold vs warm across 2 calls and vs negative-first precision
                te_s4 = make_dynamic_vbar_te(seed=37, with_callback=True)
                te_s4.set_lora("static:X:0.8", "X:0.8")
                p_nat = types.SimpleNamespace(sd_model=te_s4, extra_generation_params={})
                with mock.patch.object(prompt_route, "route", return_value="sd1"), \
                     mock.patch.object(prompt_route, "notices", return_value=[]):
                    nat_cold = native_pipeline.conds(p_nat, te_s4.clip, "a cat", "lowres", 20)
                    nat_warm = native_pipeline.conds(p_nat, te_s4.clip, "a cat", "lowres", 20)
                te_s4_neg_first = make_dynamic_vbar_te(seed=37, with_callback=True)
                te_s4_neg_first.set_lora("static:X:0.8", "X:0.8")
                neg_first = te_s4_neg_first.encode_text("lowres")
                pos_second = te_s4_neg_first.encode_text("a cat")
                nat_pos_1 = nat_cold[0][0][0][1][0][0]
                nat_neg_1 = nat_cold[1][0][0][1][0][0]
                nat_pos_2 = nat_warm[0][0][0][1][0][0]
                nat_neg_2 = nat_warm[1][0][0][1][0][0]
        finally:
            processing.StableDiffusionProcessing.cached_c[:] = saved_c_16
            processing.StableDiffusionProcessing.cached_uc[:] = saved_uc_16
            processing.StableDiffusionProcessingTxt2Img.cached_hr_c[:] = saved_hr_c_16
            processing.StableDiffusionProcessingTxt2Img.cached_hr_uc[:] = saved_hr_uc_16

        checks["dynamic TE VBAR history independence across S0, S1 hires flip, S2 eviction, S3 hires ckpt, and native routes"] = (
            s0_red_to_green
            and torch.equal(uc_s0_hist, uc_s0_direct)
            and torch.equal(c_s0_hist, c_s0_direct)
            and torch.equal(uc_s1, uc_clean_cat)
            and torch.equal(c_s1, c_clean_cat)
            and torch.equal(uc_s2, uc_clean_cat)
            and torch.equal(c_s2, c_clean_cat)
            and torch.equal(uc_s3, uc_s3_fresh)
            and torch.equal(c_s3, c_s3_fresh)
            and torch.equal(nat_pos_1, nat_pos_2)
            and torch.equal(nat_neg_1, nat_neg_2)
            and torch.equal(nat_pos_1, pos_second)
            and torch.equal(nat_neg_1, neg_first)
        )

        # F4a: zero-strength UNet LoRA leaves model.patches untouched
        zero_base, zero_patcher = make_toy_base_model()
        clip_called = []
        clip_patcher = comfy.model_patcher.ModelPatcher(
            torch.nn.Module(), torch.device("cpu"), torch.device("cpu")
        )
        fake_clip = types.SimpleNamespace(
            cond_stage_model=torch.nn.Module(),
            patcher=clip_patcher,
            clone=lambda: types.SimpleNamespace(
                patcher=clip_patcher,
                add_patches=lambda loaded, strength: clip_called.append(strength) or (),
            ),
        )
        fake_lora_sd = {"lora_unet_proj.lora_down.weight": torch.eye(4).view(4, 4, 1, 1), "lora_unet_proj.lora_up.weight": torch.eye(4).view(4, 4, 1, 1)}
        out_m_te_only, out_c_te_only = networks.load_lora_for_models(zero_patcher, fake_clip, fake_lora_sd, 0.0, 1.0, filename=lora_pos_path)
        out_m_noop, out_c_noop = networks.load_lora_for_models(zero_patcher, fake_clip, fake_lora_sd, 0.0, 0.0, filename=lora_pos_path)
        checks["F4a: load_lora_for_models with strength_model=0 leaves unet.patches empty while patching clip"] = (
            out_m_te_only is zero_patcher
            and zero_patcher.patches == {}
            and clip_called == [1.0]
            and out_m_noop is zero_patcher
            and out_c_noop is fake_clip
        )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_lora_hooks():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
