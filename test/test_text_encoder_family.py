import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SDXL = "NoobAI-XL-Vpred-v1.0+v29b"
SDXL_B = "NoobAI-XL-Vpred-v1.0-b"


def text_encoder_family_checks(tmpdir):
    import safetensors.torch
    import torch
    from modules import paths, sd_text_encoder, shared, timer as timer_mod
    from modules_forge import forge_loader, model_index, role_loader

    checks = {}
    models = os.path.join(tmpdir, "models")
    ckpt_dir = os.path.join(tmpdir, "ckpt")
    te_dir = os.path.join(models, "text_encoders")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(te_dir, exist_ok=True)
    for name, value in ((SDXL, 1.0), (SDXL_B, 2.0)):
        safetensors.torch.save_file({
            "model.diffusion_model.input_blocks.0.0.weight": torch.full((4, 4), value),
            "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": torch.full((4, 4), value),
            "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.weight": torch.full((4,), value),
        }, os.path.join(ckpt_dir, f"{name}.safetensors"))
    t5_path = os.path.join(te_dir, "t5-base.safetensors")
    safetensors.torch.save_file({"encoder.block.0.layer.0.SelfAttention.k.weight": torch.zeros((4, 4))}, t5_path)

    sa = model_index.family({"cls": "StableAudio"})
    sa_info = types.SimpleNamespace(filename=os.path.join(tmpdir, "stable-audio-open-1.0.safetensors"), model_name="stable-audio-open-1.0")
    te_models = {"t5-base": "T5_BASE"}
    loads = []

    def load_text_encoders(paths_, family, options=None):
        loads.append([os.path.basename(p) for p in paths_])
        return types.SimpleNamespace(paths=list(paths_), family=family)

    def override(option, forge_objects, info=sa_info, family=sa):
        loads.clear()
        sd_text_encoder.current_text_encoder_option = sd_text_encoder.text_encoder_options[0]
        sd_text_encoder.current_text_encoder = types.SimpleNamespace(option=sd_text_encoder.text_encoder_options[0], deactivate=lambda: None)
        out = io.StringIO()
        with mock.patch.dict(shared.opts.data, {"sd_text_encoder": option}), contextlib.redirect_stdout(out):
            try:
                result = forge_loader.maybe_override_text_encoder(forge_objects, info, family)
            except RuntimeError as e:
                result = e
        return result, out.getvalue(), list(loads)

    def loaded_label():
        return getattr(sd_text_encoder.current_text_encoder_option, "label", None)

    saved = sd_text_encoder.current_text_encoder_option, sd_text_encoder.current_text_encoder
    with mock.patch.object(paths, "models_path", models), \
            mock.patch.object(shared.cmd_opts, "ckpt_dir", ckpt_dir), \
            mock.patch.object(shared.cmd_opts, "text_encoders_dir", []), \
            mock.patch.object(role_loader, "te_model", lambda option: te_models.get(option.model_name)), \
            mock.patch.object(role_loader, "load_text_encoders", load_text_encoders):
        try:
            sd_text_encoder.list_text_encoders()
            labels = [x.label for x in sd_text_encoder.text_encoder_options]
            checks["the SDXL checkpoint is the first entry of the text encoder list, as NoobAI in the checkpoint folder of the GPU window"] = (
                labels[0] == f"TE: {SDXL}" and "TE: t5-base" in labels
            )

            # Automatic: the checkpoint has no text encoder inside, the family takes t5-base and not the first entry of the list,
            # also with the global state left on the SDXL text encoder by the checkpoint before
            fo, out, loaded = override("Automatic", forge_loader.ForgeSD("UNET", None, "VAE", None))
            checks["Automatic on a Stable Audio checkpoint loads t5-base, not the SDXL checkpoint first in the list"] = (
                loaded == [["t5-base.safetensors"]]
                and fo.clip.paths == [t5_path]
                and getattr(fo, "_separate_te_loaded", False) is True
                and loaded_label() == "TE: t5-base"
                and "first available" not in out
                and "Notice" not in out
            )

            fo, out, loaded = override("TE: t5-base", forge_loader.ForgeSD("UNET", None, "VAE", None))
            checks["an explicit t5-base loads as before, without a notice"] = (
                loaded == [["t5-base.safetensors"]] and loaded_label() == "TE: t5-base" and "Notice" not in out
            )

            fo, out, loaded = override(f"TE: {SDXL}", forge_loader.ForgeSD("UNET", None, "VAE", None))
            checks["an explicit SDXL text encoder on Stable Audio gives a notice and loads t5-base, the setting keeps its value"] = (
                loaded == [["t5-base.safetensors"]]
                and loaded_label() == "TE: t5-base"
                and f"Notice: sd_text_encoder TE: {SDXL} is not a text encoder, but Stable Audio Open uses T5_BASE (TE: t5-base)" in out
                and "the setting keeps its value" in out
            )

            fo, out, loaded = override(f"TE: {SDXL} + TE: {SDXL_B}", forge_loader.ForgeSD("UNET", None, "VAE", None))
            checks["an SDXL pair TE: A + TE: B on Stable Audio gives a notice and loads t5-base"] = (
                loaded == [["t5-base.safetensors"]] and loaded_label() == "TE: t5-base" and "Notice: sd_text_encoder" in out
            )

            built_in = types.SimpleNamespace(cond_stage_model=None)
            fo, out, loaded = override(f"TE: {SDXL}", forge_loader.ForgeSD("UNET", built_in, "VAE", None))
            checks["a checkpoint with its text encoder inside keeps it when the explicit one does not fit the family"] = (
                loaded == [] and fo.clip is built_in and "Using the checkpoint text encoder instead" in out
            )

            fo, out, loaded = override("TE: t5-base", forge_loader.ForgeSD("UNET", built_in, "VAE", None))
            checks["a checkpoint with its text encoder inside still takes an explicit one that fits"] = (
                loaded == [["t5-base.safetensors"]] and fo.clip.paths == [t5_path]
            )

            without_t5 = [x for x in sd_text_encoder.text_encoder_options if x.label != "TE: t5-base"]
            with mock.patch.object(sd_text_encoder, "text_encoder_options", without_t5):
                error, out, loaded = override("Automatic", forge_loader.ForgeSD("UNET", None, "VAE", None))
            checks["without t5-base Automatic stops with a message instead of loading another file"] = (
                isinstance(error, RuntimeError) and "Stable Audio Open needs a text encoder: put t5-base.safetensors" in str(error) and loaded == []
            )

            # load_model_for_a1111 marks the native model so that apply_text_encoder does not unload the text encoder it encodes with
            fake_unet = types.SimpleNamespace(model=types.SimpleNamespace(model_config=object()), is_dynamic=lambda: False)
            native = []
            sa_ckpt = types.SimpleNamespace(filename=sa_info.filename, model_name=sa_info.model_name, title="stable-audio-open-1.0.safetensors")
            with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "Automatic"}), \
                    mock.patch.object(role_loader, "native_diffusion_model", return_value=None), \
                    mock.patch.object(forge_loader, "load_checkpoint", return_value=(fake_unet, None, "VAE", None)), \
                    mock.patch.object(forge_loader.UnetPatcher, "from_model_patcher", return_value=fake_unet), \
                    mock.patch.object(forge_loader.torch_compile, "mark"), \
                    mock.patch.object(forge_loader, "apply_attention_override"), \
                    mock.patch.object(forge_loader.families, "describe", return_value=sa), \
                    mock.patch.object(forge_loader, "native_model", lambda timer, info, fo, dtype, device: native.append(fo) or types.SimpleNamespace()), \
                    contextlib.redirect_stdout(io.StringIO()):
                sd_model = forge_loader.load_model_for_a1111(timer_mod.Timer(), sa_ckpt, state_dict={})
            checks["the native checkpoint path marks the model as loaded with its own text encoder"] = (
                getattr(sd_model, "_separate_te_loaded", False) is True and native[0].clip.paths == [t5_path]
            )

            # Root-dir native AIO checkpoint keeps its internal CLIP under Automatic (not confused with its own CheckpointTextEncoderOption)
            aio_path = os.path.join(ckpt_dir, "flux_aio_root.safetensors")
            safetensors.torch.save_file({"double_blocks.0.img_attn.qkv.weight": torch.zeros((4, 4))}, aio_path)
            sd_text_encoder.list_text_encoders()
            flux_fam = model_index.family({"cls": "Flux"})
            aio_ckpt = types.SimpleNamespace(filename=aio_path, model_name="flux_aio_root", title="flux_aio_root.safetensors")
            aio_clip = types.SimpleNamespace(cond_stage_model=object())
            seen_output_clip = []
            native_aio = []

            def _fake_load_ckpt(*a, **kw):
                out_clip = a[3] if len(a) > 3 else kw.get("output_clip")
                seen_output_clip.append(out_clip)
                return (fake_unet, aio_clip if out_clip else None, "VAE", None)

            with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "Automatic"}), \
                    mock.patch.object(role_loader, "native_diffusion_model", return_value=None), \
                    mock.patch.object(forge_loader, "load_checkpoint", side_effect=_fake_load_ckpt), \
                    mock.patch.object(forge_loader.UnetPatcher, "from_model_patcher", return_value=fake_unet), \
                    mock.patch.object(forge_loader.torch_compile, "mark"), \
                    mock.patch.object(forge_loader, "apply_attention_override"), \
                    mock.patch.object(forge_loader.families, "describe", return_value=flux_fam), \
                    mock.patch.object(forge_loader, "native_model", lambda timer, info, fo, dtype, device: native_aio.append(fo) or types.SimpleNamespace()), \
                    contextlib.redirect_stdout(io.StringIO()):
                forge_loader.load_model_for_a1111(timer_mod.Timer(), aio_ckpt, state_dict={})

            # Classic root checkpoint also does not match itself as a separate TE
            sdxl_ckpt = types.SimpleNamespace(filename=os.path.join(ckpt_dir, f"{SDXL}.safetensors"), model_name=SDXL, title=f"{SDXL}.safetensors")
            classic_matches = forge_loader._matching_automatic_te_options(sdxl_ckpt)

            # Separate TE file with same stem inside models/text_encoders/ DOES still match
            sep_ckpt_path = os.path.join(ckpt_dir, "paired_model.safetensors")
            sep_te_path = os.path.join(te_dir, "paired_model.safetensors")
            safetensors.torch.save_file({"a": torch.zeros((2, 2))}, sep_ckpt_path)
            safetensors.torch.save_file({"b": torch.zeros((2, 2))}, sep_te_path)
            sd_text_encoder.list_text_encoders()
            paired_ckpt = types.SimpleNamespace(filename=sep_ckpt_path, model_name="paired_model", title="paired_model.safetensors")
            paired_matches = forge_loader._matching_automatic_te_options(paired_ckpt)

            checks["root AIO native and classic checkpoints keep internal CLIP under Automatic, while matching files in text_encoders still match"] = (
                seen_output_clip == [True]
                and len(native_aio) == 1
                and native_aio[0].clip is aio_clip
                and classic_matches == []
                and len(paired_matches) == 1
                and os.path.realpath(paired_matches[0].te_info.filename) == os.path.realpath(sep_te_path)
            )
        finally:
            sd_text_encoder.current_text_encoder_option, sd_text_encoder.current_text_encoder = saved

    # deactivating a text encoder with weights on the meta device, as dynamic VRAM leaves a missing one, does not fail
    encoder = sd_text_encoder.CheckpointTextEncoder(sd_text_encoder.TextEncoderInfo(filename=t5_path, title="TE: t5-base", model_name="t5-base"))
    real = torch.nn.Linear(2, 2)
    encoder.clip_model = types.SimpleNamespace(patcher=types.SimpleNamespace(unpatch_model=lambda: None), cond_stage_model=torch.nn.Sequential(torch.nn.Linear(2, 2, device="meta"), real))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        encoder.deactivate()
    checks["deactivate skips meta weights and moves the rest to the CPU"] = (
        "Error during text encoder deactivation" not in out.getvalue() and encoder.clip_model is None and real.weight.device.type == "cpu"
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
        checks = text_encoder_family_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_text_encoder_family():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
