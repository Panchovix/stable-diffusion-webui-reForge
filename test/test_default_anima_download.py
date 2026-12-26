"""CPU regression tests for default first-install Anima Base 1.0 download (VAE + TE + DiT)."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import safetensors.torch
import torch

ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_anima_dit(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    safetensors.torch.save_file(
        {
            "blocks.0.mlp.layer1.weight": torch.zeros((1, 1), dtype=torch.bfloat16),
            "llm_adapter.blocks.0.cross_attn.q_proj.weight": torch.zeros((1, 1), dtype=torch.bfloat16),
            "x_embedder.proj.1.weight": torch.zeros((2048, 68), dtype=torch.bfloat16),
        },
        path,
    )


def _write_synthetic_qwen3_06b_te(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    safetensors.torch.save_file(
        {
            "model.layers.0.post_attention_layernorm.weight": torch.zeros((1024,), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_norm.weight": torch.zeros((128,), dtype=torch.bfloat16),
        },
        path,
    )


def _write_synthetic_qwen_vae(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    safetensors.torch.save_file(
        {
            "decoder.conv_in.weight": torch.zeros((512, 16, 3, 3), dtype=torch.float16),
        },
        path,
    )


def _write_generic_ckpt(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    safetensors.torch.save_file({"test.weight": torch.arange(16).reshape(4, 4).float()}, path)


def _make_fake_download(calls, *, fail_on=None):
    writers = {
        "anima-base-v1.0.safetensors": _write_synthetic_anima_dit,
        "qwen_3_06b_base.safetensors": _write_synthetic_qwen3_06b_te,
        "qwen_image_vae.safetensors": _write_synthetic_qwen_vae,
        "NoobAI-XL-v1.1.safetensors": _write_generic_ckpt,
    }

    def _fake(url, *, model_dir, file_name=None, **kwargs):
        fname = file_name or os.path.basename(url)
        calls.append((url, os.path.abspath(model_dir), fname))
        if fail_on and fname in fail_on:
            raise OSError(f"simulated network failure for {fname}")
        dest = os.path.abspath(os.path.join(model_dir, fname))
        writers.get(fname, _write_generic_ckpt)(dest)
        return dest

    return _fake


def _reset_env(base_dir):
    from modules import catalog_scan, model_dirs, paths, sd_models, sd_text_encoder, sd_vae, shared

    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
    models_root = os.path.join(base_dir, "models")
    ckpt_root = os.path.join(models_root, "Stable-diffusion")
    os.makedirs(ckpt_root, exist_ok=True)

    paths.models_path = models_root
    sd_models.model_path = ckpt_root
    sd_vae.vae_path = os.path.abspath(os.path.join(models_root, "VAE"))

    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()
    sd_models.checkpoints_list.clear()
    sd_models.checkpoint_aliases.clear()
    sd_text_encoder.text_encoder_options = []
    sd_vae.vae_dict = {}
    shared.opts.data.update(
        {
            "dit_checkpoints": True,
            "sd_model_checkpoint": None,
            "sd_text_encoder": "Automatic",
            "sd_vae": "Automatic",
            "extra_ckpt_dirs": "",
            "extra_diffusion_models_dirs": "",
            "extra_text_encoders_dirs": "",
            "extra_vae_dirs": "",
        }
    )
    return models_root, ckpt_root


def run_checks(root_tmp):
    from modules import model_dirs, modelloader, sd_models, sd_text_encoder, sd_vae, shared
    from modules_forge import role_loader

    # Ensure sd_text_encoder is already imported (as at real startup) to verify refresh after download
    assert hasattr(sd_text_encoder, "list_text_encoders")

    # 1. Fresh install: downloads VAE -> TE -> DiT in order, indexes & wires all 3 immediately
    case1 = os.path.join(root_tmp, "case1_fresh")
    models_root, _ = _reset_env(case1)
    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
        assert [c[2] for c in calls] == [
            "qwen_image_vae.safetensors",
            "qwen_3_06b_base.safetensors",
            "anima-base-v1.0.safetensors",
        ], calls
        assert calls[0][0] == "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors"
        assert calls[1][0] == "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors"
        assert calls[2][0] == "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors"
        assert calls[0][1] == os.path.abspath(os.path.join(models_root, "VAE"))
        assert calls[1][1] == os.path.abspath(os.path.join(models_root, "text_encoders"))
        assert calls[2][1] == os.path.abspath(os.path.join(models_root, "diffusion_models"))

        chosen = sd_models.select_checkpoint()
        assert os.path.basename(chosen.filename) == "anima-base-v1.0.safetensors", chosen.filename
        assert chosen.family is not None and chosen.family.cls == "Anima", chosen.family
        assert "[Anima]" in chosen.title, chosen.title

        te_opt = role_loader.automatic_text_encoder_option(chosen.family, chosen)
        assert te_opt is not None, "Anima default TE not registered in sd_text_encoder.text_encoder_options"
        assert os.path.basename(te_opt.te_info.filename) == "qwen_3_06b_base.safetensors"

        vae_path = role_loader.vae_file(chosen.family, "vae", chosen)
        assert os.path.basename(vae_path) == "qwen_image_vae.safetensors"

        # Second list_models must not re-download anything
        calls.clear()
        sd_models.list_models()
        assert calls == [], calls
    print("PASS case1 fresh install downloads VAE + TE + DiT and resolves all 3 roles immediately")

    # 2. Pre-existing TE (nested subfolder) and VAE (extra_vae_dirs) are skipped
    case2 = os.path.join(root_tmp, "case2_existing_roles")
    models_root, _ = _reset_env(case2)
    extra_vae = os.path.join(case2, "shared_vaes")
    _write_synthetic_qwen3_06b_te(os.path.join(models_root, "text_encoders", "nested", "qwen_3_06b_base.safetensors"))
    _write_synthetic_qwen_vae(os.path.join(extra_vae, "qwen_image_vae.safetensors"))
    shared.opts.data["extra_vae_dirs"] = extra_vae
    sd_text_encoder.list_text_encoders()
    sd_vae.refresh_vae_list()

    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
    assert [c[2] for c in calls] == ["anima-base-v1.0.safetensors"], calls
    chosen = sd_models.select_checkpoint()
    assert role_loader.automatic_text_encoder_option(chosen.family, chosen) is not None
    assert os.path.realpath(role_loader.vae_file(chosen.family, "vae", chosen)) == os.path.realpath(os.path.join(extra_vae, "qwen_image_vae.safetensors"))
    print("PASS case2 existing nested TE and extra-dir VAE are skipped cleanly")

    # 3. Pre-existing lowercase models/vae/qwen_image_vae.safetensors is skipped
    case3 = os.path.join(root_tmp, "case3_lowercase_vae")
    models_root, _ = _reset_env(case3)
    _write_synthetic_qwen_vae(os.path.join(models_root, "vae", "qwen_image_vae.safetensors"))
    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
    assert [c[2] for c in calls] == ["qwen_3_06b_base.safetensors", "anima-base-v1.0.safetensors"], calls
    print("PASS case3 existing lowercase models/vae skips duplicate VAE download")

    # 4. Configured writable extra dirs receive downloads; read-only extra dir falls back to default
    case4 = os.path.join(root_tmp, "case4_extra_dirs")
    models_root, _ = _reset_env(case4)
    ro_vae = os.path.join(case4, "ro_vae")
    rw_te = os.path.join(case4, "rw_te")
    rw_diff = os.path.join(case4, "rw_diff")
    for d in (ro_vae, rw_te, rw_diff):
        os.makedirs(d, exist_ok=True)
    shared.opts.data["extra_vae_dirs"] = ro_vae
    shared.opts.data["extra_text_encoders_dirs"] = rw_te
    shared.opts.data["extra_diffusion_models_dirs"] = rw_diff

    orig_probe = model_dirs.probe_path

    def _probe_with_ro(raw, *, check_write=False, **kw):
        if check_write and raw and os.path.abspath(str(raw)) == os.path.abspath(ro_vae):
            return model_dirs.PathStatus(str(raw), os.path.abspath(str(raw)), "read_only", False, "simulated read-only", role=kw.get("role"))
        return orig_probe(raw, check_write=check_write, **kw)

    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(model_dirs, "probe_path", side_effect=_probe_with_ro), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
    assert calls[0][1] == os.path.abspath(os.path.join(models_root, "VAE")), calls[0]
    assert calls[1][1] == os.path.abspath(rw_te), calls[1]
    assert calls[2][1] == os.path.abspath(rw_diff), calls[2]
    print("PASS case4 writable extra dirs honored and read-only extra dir falls back to default dir")

    # 5. Interrupted download resumes cleanly on next launch without re-downloading completed files
    case5 = os.path.join(root_tmp, "case5_resume")
    _reset_env(case5)
    calls1 = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls1, fail_on={"qwen_3_06b_base.safetensors"})):
        sd_models.list_models()
    assert [c[2] for c in calls1] == ["qwen_image_vae.safetensors", "qwen_3_06b_base.safetensors"], calls1
    assert len(sd_models.checkpoints_list) == 0

    calls2 = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls2)):
        sd_models.list_models()
    assert [c[2] for c in calls2] == ["qwen_3_06b_base.safetensors", "anima-base-v1.0.safetensors"], calls2
    chosen = sd_models.select_checkpoint()
    assert os.path.basename(chosen.filename) == "anima-base-v1.0.safetensors"
    assert role_loader.automatic_text_encoder_option(chosen.family, chosen) is not None
    assert role_loader.vae_file(chosen.family, "vae", chosen) is not None
    print("PASS case5 interrupted download aborts cleanly and resumes only remaining files on retry")

    # 6. Suppression guards: --no-download-sd-model, existing ckpt, existing DiT, _retry_for, offline role dirs
    case6 = os.path.join(root_tmp, "case6_guards")
    models_root, ckpt_root = _reset_env(case6)

    # 6a. --no-download-sd-model
    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", True), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
    assert calls == [], calls

    # 6b. _retry_for
    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models(_retry_for=999)
    assert calls == [], calls

    # 6c. Offline extra dirs for each role suppress auto-download
    offline_dir = os.path.join(case6, "does_not_exist_offline_drive")
    for opt_key in ("extra_ckpt_dirs", "extra_diffusion_models_dirs", "extra_text_encoders_dirs", "extra_vae_dirs"):
        _reset_env(case6)
        shared.opts.data[opt_key] = offline_dir
        calls = []
        with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
             mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
             mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
            sd_models.list_models()
        assert calls == [], f"{opt_key} failed to suppress auto-download: {calls}"

    # 6d. Existing classic checkpoint suppresses Anima download
    models_root, ckpt_root = _reset_env(case6)
    _write_generic_ckpt(os.path.join(ckpt_root, "existing_classic.safetensors"))
    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
    assert calls == [], calls

    # 6e. Existing DiT suppresses Anima download
    models_root, _ = _reset_env(case6)
    _write_synthetic_anima_dit(os.path.join(models_root, "diffusion_models", "user_other_dit.safetensors"))
    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
    assert calls == [], calls

    # 6f. dit_checkpoints=False falls back to classic checkpoint (not Anima)
    _reset_env(case6)
    shared.opts.data["dit_checkpoints"] = False
    calls = []
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=_make_fake_download(calls)):
        sd_models.list_models()
    assert [c[2] for c in calls] == [sd_models.DEFAULT_CLASSIC_CHECKPOINT_NAME], calls
    print("PASS case6 all suppression guards and classic fallback verified")

    # 7. Real load_file_from_url with empty (0-byte) placeholders and truncated/corrupt files
    import requests
    bank_dir = os.path.join(root_tmp, "case7_bank")
    os.makedirs(bank_dir, exist_ok=True)
    bank = {}
    for fname, writer in (
        ("qwen_image_vae.safetensors", _write_synthetic_qwen_vae),
        ("qwen_3_06b_base.safetensors", _write_synthetic_qwen3_06b_te),
        ("anima-base-v1.0.safetensors", _write_synthetic_anima_dit),
    ):
        fp = os.path.join(bank_dir, fname)
        writer(fp)
        bank[fname] = Path(fp).read_bytes()

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload
            self.headers = {"content-length": str(len(payload))}
            self.status_code = 200

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size=1024):
            return iter([self._payload])

    # 7a. 0-byte TE or 0-byte DiT recovers cleanly via real load_file_from_url
    for label, rel_target in (
        ("zero_te", os.path.join("text_encoders", "qwen_3_06b_base.safetensors")),
        ("zero_dit", os.path.join("diffusion_models", "anima-base-v1.0.safetensors")),
    ):
        models_root, _ = _reset_env(os.path.join(root_tmp, f"case7_{label}"))
        target = Path(models_root) / rel_target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
        fetched = []

        def _fake_get(url, **kw):
            name = url.rsplit("/", 1)[1]
            fetched.append(name)
            return _FakeResp(bank[name])

        with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
             mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
             mock.patch.object(requests, "get", side_effect=_fake_get):
            sd_models.list_models()
            assert len(sd_models.checkpoints_list) == 1, (label, sd_models.checkpoints_list)
            assert sorted(fetched) == sorted(bank.keys()), (label, fetched)
            for fname, expected_bytes in bank.items():
                matches = list(Path(models_root).rglob(fname))
                assert len(matches) == 1 and matches[0].read_bytes() == expected_bytes, (label, fname)
            fetched.clear()
            sd_models.list_models()
            assert fetched == [], (label, fetched)

    # 7b. Non-empty truncated VAE or TE is NOT overwritten and prevents publishing a broken DiT
    for label, rel_target in (
        ("truncated_vae", os.path.join("VAE", "qwen_image_vae.safetensors")),
        ("truncated_te", os.path.join("text_encoders", "qwen_3_06b_base.safetensors")),
    ):
        models_root, _ = _reset_env(os.path.join(root_tmp, f"case7_{label}"))
        target = Path(models_root) / rel_target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"TRUNCATED")
        fetched = []

        def _fake_get_trunc(url, **kw):
            name = url.rsplit("/", 1)[1]
            fetched.append(name)
            return _FakeResp(bank[name])

        with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
             mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
             mock.patch.object(requests, "get", side_effect=_fake_get_trunc):
            sd_models.list_models()
        assert fetched == [], (label, fetched)
        assert len(sd_models.checkpoints_list) == 0, (label, sd_models.checkpoints_list)
        assert target.read_bytes() == b"TRUNCATED", "must not overwrite existing non-empty file"

    print("PASS case7 real downloader recovers 0-byte placeholders and aborts safely on truncated safetensors")


def test_default_anima_download():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            str(ROOT / "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--no-download-sd-model",
            "--data-dir",
            data,
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401

        run_checks(os.path.join(data, "cases"))
        print("OK")
