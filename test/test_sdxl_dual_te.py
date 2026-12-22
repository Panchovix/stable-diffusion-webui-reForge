import importlib
import os
import subprocess
import sys
import tempfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sdxl_dual_te_checks(tmpdir):
    import safetensors.torch
    import torch
    import comfy.sd
    from modules import infotext_utils, paths, sd_text_encoder, shared

    checks = {}

    te_dir = os.path.join(tmpdir, "models", "text_encoders")
    extra_te_dir = os.path.join(tmpdir, "extra_te")
    ckpt_dir = os.path.join(tmpdir, "models", "Stable-diffusion")
    pair_a = os.path.join(te_dir, "pair_default")
    pair_b = os.path.join(extra_te_dir, "pair_extra")
    os.makedirs(pair_a, exist_ok=True)
    os.makedirs(pair_b, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    def write_st(path, tensors):
        safetensors.torch.save_file(tensors, path)

    # Create two folder pairs (2 safetensors each)
    p_a1 = os.path.join(pair_a, "01_l.safetensors")
    p_a2 = os.path.join(pair_a, "02_g.safetensors")
    write_st(p_a1, {"text_model.encoder.layers.0.self_attn.q_proj.weight": torch.ones((4, 4))})
    write_st(p_a2, {"text_model.encoder.layers.30.mlp.fc1.weight": torch.ones((4, 4))})

    p_b1 = os.path.join(pair_b, "01_l.safetensors")
    p_b2 = os.path.join(pair_b, "02_g.safetensors")
    write_st(p_b1, {"text_model.encoder.layers.0.self_attn.q_proj.weight": torch.ones((4, 4))})
    write_st(p_b2, {"text_model.encoder.layers.30.mlp.fc1.weight": torch.ones((4, 4))})

    # Create two synthetic SDXL checkpoints with UNet + CLIP-L + CLIP-G weights
    ckpt_a = os.path.join(ckpt_dir, "ckptA.safetensors")
    ckpt_b = os.path.join(ckpt_dir, "ckptB.safetensors")
    write_st(ckpt_a, {
        "model.diffusion_model.input_blocks.0.0.weight": torch.full((4, 4), 9.0),
        "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": torch.full((4, 4), 1.0),
        "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.weight": torch.full((4,), 2.0),
    })
    write_st(ckpt_b, {
        "model.diffusion_model.input_blocks.0.0.weight": torch.full((4, 4), 8.0),
        "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": torch.full((4, 4), 3.0),
        "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.weight": torch.full((4,), 4.0),
    })

    with mock.patch.object(paths, "models_path", os.path.join(tmpdir, "models")), \
            mock.patch.object(shared.cmd_opts, "ckpt_dir", ckpt_dir), \
            mock.patch.object(shared.cmd_opts, "text_encoders_dir", [extra_te_dir]):
        sd_text_encoder.list_text_encoders()

    labels = [x.label for x in sd_text_encoder.text_encoder_options]
    checks["list_text_encoders finds L+G folder pairs in both models/text_encoders and --text-encoders-dir"] = (
        "TE: pair_default (L+G)" in labels and "TE: pair_extra (L+G)" in labels
    )

    # Selective extraction from ckptA (clip_l) and ckptB (clip_g), ignoring model.diffusion_model.*
    captured = {}

    def fake_load_te_sds(state_dicts=None, embedding_directory=None, clip_type=None, **kwargs):
        captured["state_dicts"] = state_dicts
        captured["clip_type"] = clip_type
        return "FAKE_DUAL_CLIP"

    opt_combo = sd_text_encoder.get_text_encoder_option("TE: ckptA + TE: ckptB")
    checks["get_text_encoder_option resolves 'TE: ckptA + TE: ckptB' into a dual-file option"] = (
        opt_combo is not None
        and opt_combo.te_info.filenames == [ckpt_a, ckpt_b]
        and sd_text_encoder.infotext_name(opt_combo.te_info) == "ckptA.safetensors+ckptB.safetensors"
    )

    with mock.patch.object(comfy.sd, "load_text_encoder_state_dicts", fake_load_te_sds):
        te_obj = opt_combo.create_text_encoder()
        loaded_clip = te_obj._load_clip_from_checkpoint()

    sd_l, sd_g = captured["state_dicts"]
    checks["_load_sdxl_dual_clip extracts only clip_l from file 1 and clip_g from file 2 without UNet keys"] = (
        loaded_clip == "FAKE_DUAL_CLIP"
        and captured["clip_type"] == comfy.sd.CLIPType.STABLE_DIFFUSION
        and list(sd_l.keys()) == ["text_model.embeddings.token_embedding.weight"]
        and torch.equal(sd_l["text_model.embeddings.token_embedding.weight"], torch.full((4, 4), 1.0))
        and list(sd_g.keys()) == ["transformer.resblocks.0.ln_1.weight"]
        and torch.equal(sd_g["transformer.resblocks.0.ln_1.weight"], torch.full((4,), 4.0))
    )

    # Infotext pasting without Family resolves Text encoder
    info_str = (
        "portrait\n"
        "Steps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 1024x1024, "
        "Text encoder: ckptA.safetensors+ckptB.safetensors"
    )
    parsed = infotext_utils.parse_generation_parameters(info_str, skip_fields=[])
    checks["parse_generation_parameters resolves dual Text encoder without Family"] = (
        parsed.get("Text encoder") == "TE: ckptA + TE: ckptB"
    )

    from modules_forge import family_controls
    err_ok = family_controls.role_error({"sd_text_encoder": "TE: ckptA + TE: ckptB"})
    err_bad = family_controls.role_error({"sd_text_encoder": "TE: ckptA + TE: missing_te"})
    checks["family_controls.role_error accepts valid dual TE combo and rejects missing TE"] = (
        err_ok is None and isinstance(err_bad, str) and "missing_te" in err_bad
    )

    # Checkpoints with '+' in filename (e.g. NoobAI-XL-Vpred-v1.0+v29b) resolve in both '+' and infotext formats
    import hashlib
    import types
    from modules import processing, sd_models, timer as timer_mod
    from modules_forge import forge_loader

    ckpt_plus = os.path.join(ckpt_dir, "NoobAI-XL-Vpred-v1.0+v29b.safetensors")
    ckpt_eps = os.path.join(ckpt_dir, "zz-sdxl-eps.safetensors")
    write_st(ckpt_eps, {
        "model.diffusion_model.input_blocks.0.0.weight": torch.full((4, 4), 7.0),
        "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": torch.full((4, 4), 1.5),
        "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.weight": torch.full((4,), 2.5),
    })
    write_st(ckpt_plus, {
        "model.diffusion_model.input_blocks.0.0.weight": torch.full((4, 4), 6.0),
        "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": torch.full((4, 4), 3.5),
        "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.weight": torch.full((4,), 5.5),
    })

    with mock.patch.object(paths, "models_path", os.path.join(tmpdir, "models")), \
            mock.patch.object(shared.cmd_opts, "ckpt_dir", ckpt_dir), \
            mock.patch.object(shared.cmd_opts, "text_encoders_dir", [extra_te_dir]):
        sd_text_encoder.list_text_encoders()

    combo_label = "TE: zz-sdxl-eps + TE: NoobAI-XL-Vpred-v1.0+v29b"
    infotext_plus = "zz-sdxl-eps.safetensors+NoobAI-XL-Vpred-v1.0+v29b.safetensors"
    opt_plus_space = sd_text_encoder.get_text_encoder_option(combo_label)
    opt_plus_raw = sd_text_encoder.get_text_encoder_option(infotext_plus)
    parsed_plus = infotext_utils.parse_generation_parameters(
        f"portrait\nSteps: 2, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 64x64, Text encoder: {infotext_plus}",
        skip_fields=[],
    )
    checks["dual TE combo with '+' inside checkpoint name resolves via get_text_encoder_option and infotext"] = (
        opt_plus_space is not None
        and opt_plus_space.te_info.filenames == [ckpt_eps, ckpt_plus]
        and opt_plus_raw is not None
        and opt_plus_raw.te_info.filenames == [ckpt_eps, ckpt_plus]
        and parsed_plus.get("Text encoder") == combo_label
    )

    # maybe_override_text_encoder + load_model_for_a1111 honor dual TE combo and set _separate_te_loaded
    saved_te_opt = sd_text_encoder.current_text_encoder_option
    saved_te_obj = sd_text_encoder.current_text_encoder
    try:
        fake_dual_clip = types.SimpleNamespace(
            cond_stage_model=types.SimpleNamespace(
                clip_l=torch.nn.Identity(),
                clip_g=torch.nn.Identity(),
                requires_grad_=lambda *a, **kw: None,
            ),
        )
        fake_unet_mp = types.SimpleNamespace(
            model=types.SimpleNamespace(
                model_config=types.SimpleNamespace(unet_config={}),
                model_type=types.SimpleNamespace(),
                diffusion_model=types.SimpleNamespace(in_channels=4, dtype=torch.float32),
                latent_format=types.SimpleNamespace(latent_channels=4),
                requires_grad_=lambda *a, **kw: None,
                state_dict=lambda: {},
            ),
            load_device=torch.device("cpu"),
            is_dynamic=lambda: False,
            cached_patcher_init=None,
        )
        fake_vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(requires_grad_=lambda *a, **kw: None))
        forge_objs = forge_loader.ForgeSD(fake_unet_mp, "ORIG_CLIP", fake_vae, None)
        ckpt_info_plus = types.SimpleNamespace(
            filename=ckpt_plus,
            model_name="NoobAI-XL-Vpred-v1.0+v29b",
            title="NoobAI-XL-Vpred-v1.0+v29b.safetensors",
            metadata={},
            calculate_shorthash=lambda: "abcd1234",
        )
        with mock.patch.dict(shared.opts.data, {"sd_text_encoder": combo_label}), \
                mock.patch.object(comfy.sd, "load_text_encoder_state_dicts", return_value=fake_dual_clip), \
                mock.patch.object(forge_loader.family_ui, "text_encoder_fits", return_value=True):
            res_fo = forge_loader.maybe_override_text_encoder(forge_objs, ckpt_info_plus)
        override_ok = (
            res_fo.clip is fake_dual_clip
            and getattr(res_fo, "_separate_te_loaded", False) is True
        )

        captured_load_clip = []
        def fake_load_checkpoint(sd, metadata, model_options, output_clip, compile_at_load):
            captured_load_clip.append(output_clip)
            return (fake_unet_mp, None, fake_vae, None)

        fake_family = types.SimpleNamespace(sampling_mode="a1111", texts=[("clip_l", 1, 1), ("clip_g", 1, 1)], sizes=[(1024, 1024)])
        with mock.patch.dict(shared.opts.data, {"sd_text_encoder": combo_label}), \
                mock.patch.object(forge_loader.role_loader, "native_diffusion_model", return_value=None), \
                mock.patch.object(forge_loader, "load_checkpoint", side_effect=fake_load_checkpoint), \
                mock.patch.object(forge_loader.UnetPatcher, "from_model_patcher", return_value=fake_unet_mp), \
                mock.patch.object(forge_loader.torch_compile, "mark"), \
                mock.patch.object(forge_loader, "apply_attention_override"), \
                mock.patch.object(forge_loader.families, "describe", return_value=fake_family), \
                mock.patch.object(forge_loader.family_ui, "text_encoder_fits", return_value=True), \
                mock.patch.object(forge_loader, "wrap_clip", side_effect=lambda clip, name, *a: torch.nn.Identity()), \
                mock.patch.object(forge_loader, "weights_info", return_value={"text": "fp32"}), \
                mock.patch.object(forge_loader, "extend_sdxl"), \
                mock.patch.object(comfy.sd, "load_text_encoder_state_dicts", return_value=fake_dual_clip):
            loaded_sd_model = forge_loader.load_model_for_a1111(timer_mod.Timer(), ckpt_info_plus, state_dict={})
        checks["maybe_override_text_encoder and load_model_for_a1111 load dual TE combo and set _separate_te_loaded"] = (
            override_ok
            and captured_load_clip == [False]
            and getattr(loaded_sd_model, "_separate_te_loaded", False) is True
            and loaded_sd_model.forge_objects.clip is fake_dual_clip
        )
    finally:
        sd_text_encoder.current_text_encoder_option = saved_te_opt
        sd_text_encoder.current_text_encoder = saved_te_obj

    # cached_params invalidates on sd_text_encoder / cond_stage_model, creates distinct pixels, and create_infotext writes/omits Text encoder
    class ToyCondStage:
        def __init__(self, scale):
            self.scale = scale

        def encode(self, prompts):
            return torch.full((len(prompts), 2, 4), float(self.scale))

    def make_sd_model(scale, separate_loaded):
        m = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(model_name="NoobAI-XL-Vpred-v1.0+v29b", title="NoobAI"),
            cond_stage_model=ToyCondStage(scale),
            sd_model_hash="00001111",
            sd_model_name="NoobAI",
            sd_vae_hash="22223333",
            sd_vae_name="vae",
            is_sdxl=True,
            _separate_te_loaded=separate_loaded,
            get_learned_conditioning=lambda prompts: torch.full((len(prompts), 2, 4), float(scale)),
        )
        return m

    saved_te_opt2 = sd_text_encoder.current_text_encoder_option
    try:
        model_auto = make_sd_model(1.0, False)
        model_dual = make_sd_model(2.5, True)
        model_auto2 = make_sd_model(1.0, False)

        # Share same cache tuple across runs as txt2img does across generations
        shared_c = [None, None]
        def run_with_shared_cache(sd_m, te_opt_str, loaded_opt):
            with mock.patch.dict(shared.opts.data, {"sd_text_encoder": te_opt_str}), \
                    mock.patch.object(sd_text_encoder, "current_text_encoder_option", loaded_opt), \
                    mock.patch.object(sd_models.model_data, "sd_model", sd_m):
                p = processing.StableDiffusionProcessingTxt2Img(
                    sd_model=sd_m,
                    prompt="a cat",
                    negative_prompt="lowres",
                    steps=2,
                    width=64,
                    height=64,
                    seed=12345,
                )
                p.setup_prompts()
                p.all_seeds = [12345]
                p.all_subseeds = [0]
                p.sd_model_hash = sd_m.sd_model_hash
                p.sd_model_name = sd_m.sd_model_name
                p.sd_vae_hash = sd_m.sd_vae_hash
                p.sd_vae_name = sd_m.sd_vae_name
                key = p.cached_params(["a cat"], 2, p.extra_network_data)
                cond = p.get_conds_with_caching(
                    lambda m, prompts, *a: m.get_learned_conditioning(prompts),
                    ["a cat"],
                    2,
                    [shared_c],
                    p.extra_network_data,
                )
                pix = hashlib.sha256((torch.zeros((1, 4, 8, 8)) + cond.mean()).numpy().tobytes()).hexdigest()[:16]
                info = processing.create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds)
                return key, pix, info

        key_auto1, sha_auto1, info_auto1 = run_with_shared_cache(model_auto, "Automatic", None)
        key_doble1, sha_doble1, info_doble1 = run_with_shared_cache(model_dual, combo_label, opt_plus_space)
        key_doble2, sha_doble2, info_doble2 = run_with_shared_cache(model_dual, combo_label, opt_plus_space)
        key_auto2, sha_auto2, info_auto2 = run_with_shared_cache(model_auto2, "Automatic", None)

        checks["cached_params, pixels, and non-native create_infotext distinguish Automatic vs dual TE combo"] = (
            key_auto1 != key_doble1
            and sha_auto1 != sha_doble1
            and sha_doble1 == sha_doble2
            and sha_auto2 == sha_auto1
            and f"Text encoder: {infotext_plus}" in info_doble1
            and "Text encoder:" not in info_auto1
            and "Text encoder:" not in info_auto2
        )
    finally:
        sd_text_encoder.current_text_encoder_option = saved_te_opt2

    # A real Conditioner with fixed nonzero text embeddings makes text and geometry easy to distinguish.
    from modules import prompt_parser, sd_models_xl

    class FixedText(torch.nn.Module):
        input_key = "txt"

        def forward(self, batch):
            return torch.ones(len(batch), 3, 4), torch.ones(len(batch), 2)

    model = make_sd_model(1.0, False)
    model.conditioner = sd_models_xl.Conditioner([FixedText(), sd_models_xl.SizeEmbedder("original_size_as_tuple", 8)])
    blank = prompt_parser.SdConditioning([""], is_negative_prompt=True, width=640, height=384)
    cache = [None, None]
    with mock.patch.object(sd_models.model_data, "sd_model", model), mock.patch.object(sd_models_xl, "move_clip_to_gpu"), \
            mock.patch.dict(shared.opts.data, {"sdxl_zero_neg": True}):
        p = processing.StableDiffusionProcessingTxt2Img(sd_model=model, prompt="cat", negative_prompt="", steps=2, width=640, height=384, seed=42)
        def condition(prompts=blank):
            return p.get_conds_with_caching(
                lambda m, texts, *args: sd_models_xl.get_learned_conditioning(m, texts), prompts, 2, [cache], p.extra_network_data
            )
        zero = condition()
        assert condition() is zero
        shared.opts.data["sdxl_zero_neg"] = False
        encoded = condition()
        p.setup_prompts()
        info = processing.create_infotext(p, p.all_prompts, [42], [0])
        shared.opts.data["sdxl_zero_neg"] = True
        again = condition()
        settings = infotext_utils.parse_generation_parameters(info, [], extract_styles=False)
        checks["empty negative toggle invalidates cached SDXL conditioning and preserves geometry"] = (
            not zero["crossattn"].any() and not zero["vector"][:, :2].any()
            and encoded["crossattn"].all() and encoded["vector"][:, :2].all()
            and torch.equal(encoded["vector"][:, 2:], zero["vector"][:, 2:])
            and torch.equal(again["crossattn"], zero["crossattn"])
            and ("SDXL zero negative", "sdxl_zero_neg", False) in infotext_utils.get_override_settings(settings)
        )
        for texts, negative in [([""], False), ([" "], True), (["", "noise"], True)]:
            batch = prompt_parser.SdConditioning(texts, is_negative_prompt=negative, width=640, height=384)
            direct = sd_models_xl.get_learned_conditioning(model, batch)
            assert direct["crossattn"].all() and direct["vector"][:, :2].all()
        with mock.patch.dict(shared.opts.data, {"strip_whitespaces": False}):
            p.all_negative_prompts = ["  negative  "]
            raw = processing.create_infotext(p, ["  red\n\tblue  "], [42], [0])
            roundtrip = infotext_utils.parse_generation_parameters(raw, [], extract_styles=False)
            checks["literal prompt export and import preserve outer and internal spaces"] = (
                roundtrip["Prompt"] == "  red\n\tblue  " and roundtrip["Negative prompt"] == "  negative  "
            )

    # Non-CLIP TE (e.g. T5-base for StableAudio) is returned by get_text_encoder_option, works in maybe_override_text_encoder,
    # rejected in SDXL '+' pairs, and filtered by apply_text_encoder only when an A1111 model is active
    t5_path = os.path.join(te_dir, "t5-base.safetensors")
    write_st(t5_path, {"encoder.block.0.layer.0.SelfAttention.k.weight": torch.zeros((4, 4))})
    with mock.patch.object(paths, "models_path", os.path.join(tmpdir, "models")), \
            mock.patch.object(shared.cmd_opts, "ckpt_dir", ckpt_dir), \
            mock.patch.object(shared.cmd_opts, "text_encoders_dir", [extra_te_dir]):
        sd_text_encoder.list_text_encoders()

    t5_opt = sd_text_encoder.get_text_encoder_option("TE: t5-base")
    t5_combo_bad = sd_text_encoder.get_text_encoder_option("TE: t5-base + TE: ckptB")
    clip_combo_ok = sd_text_encoder.get_text_encoder_option("TE: ckptA + TE: ckptB")

    from modules_forge import role_loader

    sa_family = types.SimpleNamespace(name="StableAudio", clip_type="STABLE_AUDIO", sampling_mode="native")
    sa_forge_objs = forge_loader.ForgeSD("FAKE_UNET", None, "FAKE_VAE", None)
    sa_ckpt_info = types.SimpleNamespace(filename=ckpt_plus, model_name="stable-audio-open-1.0")
    saved_te_opt3 = sd_text_encoder.current_text_encoder_option
    saved_te_obj3 = sd_text_encoder.current_text_encoder
    try:
        with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: t5-base"}), \
                mock.patch.object(role_loader, "load_text_encoders", return_value="FAKE_T5_CLIP"):
            sa_res = forge_loader.maybe_override_text_encoder(sa_forge_objs, sa_ckpt_info, family=sa_family)

        sd_text_encoder.current_text_encoder_option = opt_plus_space
        sd_text_encoder.current_text_encoder = types.SimpleNamespace(
            option=opt_plus_space,
            deactivate=lambda: None,
        )
        a1111_model = types.SimpleNamespace(family=None)
        with mock.patch.object(sd_models.model_data, "sd_model", a1111_model):
            sd_text_encoder.apply_text_encoder("TE: t5-base")
        after_a1111_opt = sd_text_encoder.current_text_encoder_option

        with mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(family=sa_family)), \
                mock.patch.object(comfy.sd, "load_clip", return_value="FAKE_T5_CLIP"):
            sd_text_encoder.apply_text_encoder("TE: t5-base")
        after_native_opt = sd_text_encoder.current_text_encoder_option
    finally:
        sd_text_encoder.current_text_encoder_option = saved_te_opt3
        sd_text_encoder.current_text_encoder = saved_te_obj3

    checks["non-CLIP TE resolves directly for native families, rejects SDXL '+' combos, and filters only on A1111 models in apply_text_encoder"] = (
        t5_opt is not None
        and t5_opt.label == "TE: t5-base"
        and sa_res.clip == "FAKE_T5_CLIP"
        and clip_combo_ok is not None
        and t5_combo_bad is None
        and after_a1111_opt is None
        and after_native_opt == t5_opt
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = sdxl_dual_te_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_sdxl_dual_te():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
