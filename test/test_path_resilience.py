import concurrent.futures
import errno
import importlib
import io
import json
import ntpath
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path, PureWindowsPath
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_st(path, tensors=None):
    import torch
    import safetensors.torch

    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tensors is None:
        tensors = {"test.weight": torch.arange(16).reshape(4, 4).float()}
    safetensors.torch.save_file(tensors, path)


def _raises(exc_types, fn):
    try:
        fn()
    except exc_types:
        return True
    except Exception:
        return False
    return False


def check_cli_uri_and_hide_dir_config(data):
    """Run two isolated subprocesses: URI CLI ControlNet flags and --hide-ui-dir-config."""
    uri_script = """
import json, os, sys
ROOT, DATA = sys.argv[1], sys.argv[2]
os.chdir(DATA)
sys.path.insert(0, ROOT)
sys.argv = [
    os.path.join(ROOT, 'launch.py'),
    '--always-cpu', '--skip-prepare-environment', '--skip-load-model-at-start',
    '--no-download-sd-model', '--data-dir', DATA,
    '--controlnet-dir', 'smb://nas.invalid/modelos/cn',
    '--controlnet-preprocessor-models-dir', 'smb://nas.invalid/modelos/pre',
]
from modules_forge import bootstrap
bootstrap.initialize()
from modules import shared_init
shared_init.initialize()
from modules_forge import shared as forge_shared
from modules import shared
print(json.dumps({
    'cmd_cn': str(shared.cmd_opts.controlnet_dir),
    'cmd_pre': str(shared.cmd_opts.controlnet_preprocessor_models_dir),
    'forge_cn': forge_shared.controlnet_dir,
    'forge_pre': forge_shared.preprocessor_dir,
    'stray_smb_dir': os.path.exists(os.path.join(DATA, 'smb:')),
}))
"""
    r1 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", uri_script, ROOT, data],
        cwd=data,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    info1 = json.loads(r1.stdout.strip().splitlines()[-1])
    uri_ok = (
        info1["cmd_cn"] == "smb://nas.invalid/modelos/cn"
        and info1["cmd_pre"] == "smb://nas.invalid/modelos/pre"
        and info1["forge_cn"] == "smb://nas.invalid/modelos/cn"
        and info1["forge_pre"] == "smb://nas.invalid/modelos/pre"
        and not info1["stray_smb_dir"]
    )

    hide_script = """
import json, os, sys
ROOT, DATA = sys.argv[1], sys.argv[2]
sys.path.insert(0, ROOT)
sys.argv = [
    os.path.join(ROOT, 'launch.py'),
    '--always-cpu', '--skip-prepare-environment', '--skip-load-model-at-start',
    '--no-download-sd-model', '--hide-ui-dir-config', '--data-dir', DATA,
]
from modules_forge import bootstrap
bootstrap.initialize()
from modules import shared_init
shared_init.initialize()
import modules.processing
from modules import extensions, modelloader, scripts, shared, ui
modelloader.load_upscalers()
extensions.list_extensions()
scripts.load_scripts()
shared.opts.data['extra_lora_dirs'] = '/secret/hidden/lora_root'
shared.opts.data['additional_networks_extra_lora_path'] = '/secret/hidden/legacy_lora'
demo = ui.create_ui()
cfg = demo.get_config_file()
comps = {c.get('props', {}).get('elem_id'): c for c in cfg['components'] if c.get('props', {}).get('elem_id')}
status_c = comps.get('setting_model_dirs_status')
refresh_c = comps.get('refresh_model_dirs_status')
status_str = json.dumps(status_c, default=str) if status_c else ''
print(json.dumps({
    'in_restricted': 'model_dirs_status' in shared.restricted_opts,
    'status_visible': status_c['props'].get('visible') if status_c else False,
    'status_value': status_c['props'].get('value') if status_c else '',
    'refresh_exists': refresh_c is not None,
    'leaks_secret': '/secret/hidden/' in status_str,
}))
"""
    r2 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", hide_script, ROOT, data],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert r2.returncode == 0, r2.stdout + r2.stderr
    info2 = json.loads(r2.stdout.strip().splitlines()[-1])
    hide_ok = (
        info2["in_restricted"] is True
        and info2["status_visible"] is False
        and info2["status_value"] == ""
        and info2["refresh_exists"] is False
        and info2["leaks_secret"] is False
    )
    return uri_ok and hide_ok


def run_all_checks(data):
    import gradio as gr
    from PIL import Image
    import torch
    from modules import (
        cache,
        images,
        model_dirs,
        modelloader,
        paths_internal,
        postprocessing,
        processing,
        sd_models,
        sd_text_encoder,
        sd_vae,
        shared,
        shared_items,
        ui,
        ui_common,
        ui_extra_networks,
        ui_settings,
        ui_tempdir,
    )
    from modules.api import api, models as api_models
    from modules_forge import media, mesh_export, model_index, role_loader, three_d_tools, user_presets
    import networks as lora_networks
    from lib_controlnet import global_state as cn_state

    checks = {}

    # 1. Cold start, concurrency coalescing, 2-slow-worker non-starvation, getdents next() timeout, and recovery
    probe_dir = os.path.join(data, "probe_healthy")
    slow1 = os.path.join(data, "probe_slow1")
    slow2 = os.path.join(data, "probe_slow2")
    next_hang = os.path.join(data, "probe_next_hang")
    for d in (probe_dir, slow1, slow2, next_hang):
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(next_hang, "entry.txt"), "w", encoding="utf-8") as fh:
        fh.write("x")

    t0 = time.monotonic()
    st_cold = model_dirs.probe_path(probe_dir, check_write=True, timeout=0.15)
    dt_cold = time.monotonic() - t0

    b16 = threading.Barrier(16)

    def _run_concurrent_val(idx):
        b16.wait()
        return model_dirs.validate_output_dir(probe_dir, label=f"w-{idx}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        res16 = list(pool.map(_run_concurrent_val, range(16)))
    conc16_ok = (
        len(res16) == 16
        and all(r.ok and r.code == "ok" for r in res16)
        and [r.role for r in res16] == [f"w-{i}" for i in range(16)]
    )

    orig_scandir = os.scandir
    slow65_calls = [0]
    slow65_lock = threading.Lock()

    def _slow65_scandir(p):
        if os.path.normpath(p) == os.path.normpath(probe_dir):
            with slow65_lock:
                slow65_calls[0] += 1
            time.sleep(0.065)
        return orig_scandir(p)

    model_dirs.invalidate_probe_cache()
    with mock.patch.object(model_dirs._OS, "scandir", side_effect=_slow65_scandir):
        b4 = threading.Barrier(4)

        def _worker4(idx):
            b4.wait()
            return model_dirs.probe_path(probe_dir, check_write=(idx >= 2), role=f"c-{idx}", timeout=0.5)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            res4 = list(pool.map(_worker4, range(4)))
    coalesce_ok = (
        all(r.ok and r.code == "ok" for r in res4)
        and [r.role for r in res4] == ["c-0", "c-1", "c-2", "c-3"]
        and slow65_calls[0] <= 2
    )

    gate = threading.Event()
    next_gate = threading.Event()

    class _SlowNextIter:
        def __init__(self, inner, mode):
            self._inner = inner
            self._mode = mode

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def __iter__(self):
            return self

        def __next__(self):
            if self._mode == "estale":
                raise OSError(errno.ESTALE, "Stale file handle")
            next_gate.wait(timeout=2.0)
            return next(self._inner)

    def _gated_scandir(p):
        np = os.path.normpath(p)
        if np in (slow1, slow2):
            gate.wait(timeout=2.0)
        if np == next_hang:
            return _SlowNextIter(orig_scandir(p), "hang")
        return orig_scandir(p)

    model_dirs.invalidate_probe_cache()
    with mock.patch.object(model_dirs._OS, "scandir", side_effect=_gated_scandir):
        st_s1 = model_dirs.probe_path(slow1, timeout=0.05, force_refresh=True)
        st_s2 = model_dirs.probe_path(slow2, timeout=0.05, force_refresh=True)
        t_h = time.monotonic()
        st_h = model_dirs.probe_path(probe_dir, timeout=0.25, force_refresh=True)
        dt_h = time.monotonic() - t_h
        st_nh = model_dirs.probe_path(next_hang, timeout=0.05, force_refresh=True)
        gate.set()
        next_gate.set()
        time.sleep(0.06)
        st_s1_rec = model_dirs.probe_path(slow1, timeout=0.2)

    def _estale_next_scandir(p):
        if os.path.normpath(p) == os.path.normpath(next_hang):
            return _SlowNextIter(orig_scandir(p), "estale")
        return orig_scandir(p)

    model_dirs.invalidate_probe_cache()
    with mock.patch.object(model_dirs._OS, "scandir", side_effect=_estale_next_scandir):
        st_estale = model_dirs.probe_path(next_hang, timeout=0.2, force_refresh=True)

    checks["cold-start, 16-way coalescing, 2-slow-worker non-starvation, scandir next() ESTALE/timeout, and recovery"] = (
        st_cold.ok
        and dt_cold < 0.12
        and conc16_ok
        and coalesce_ok
        and st_s1.code == "timeout"
        and st_s2.code == "timeout"
        and st_h.ok
        and dt_h < 0.15
        and st_nh.code == "timeout"
        and st_s1_rec.ok
        and not st_estale.ok
        and st_estale.code == "network_error"
    )

    # 2. Unmounted fstab (with residual files) vs mounted volume, symlinks, direct --ckpt/--vae-path, and live read guards
    vol_off = os.path.join(data, "vol_off")
    vol_on = os.path.join(data, "vol_on")
    healthy_root = os.path.join(data, "healthy_root")
    for sub in ("checkpoints", "loras", "vaes", "tes", "controlnet", "diffusion_models"):
        os.makedirs(os.path.join(vol_off, sub), exist_ok=True)
        os.makedirs(os.path.join(vol_on, sub), exist_ok=True)
        os.makedirs(os.path.join(healthy_root, sub), exist_ok=True)
    with open(os.path.join(vol_off, "leftover.txt"), "w", encoding="utf-8") as fh:
        fh.write("residual")

    off_ckpt = os.path.join(vol_off, "checkpoints", "residual_ckpt.safetensors")
    on_ckpt = os.path.join(vol_on, "checkpoints", "mounted_ckpt.safetensors")
    off_lora = os.path.join(vol_off, "loras", "residual_lora.safetensors")
    on_lora = os.path.join(vol_on, "loras", "mounted_lora.safetensors")
    off_vae = os.path.join(vol_off, "vaes", "residual_vae.safetensors")
    on_vae = os.path.join(vol_on, "vaes", "mounted_vae.safetensors")
    off_te = os.path.join(vol_off, "tes", "residual_te.safetensors")
    on_te = os.path.join(vol_on, "tes", "mounted_te.safetensors")
    off_cn = os.path.join(vol_off, "controlnet", "residual_cn.safetensors")
    on_cn = os.path.join(vol_on, "controlnet", "mounted_cn.safetensors")
    off_dm = os.path.join(vol_off, "diffusion_models", "residual_dm.safetensors")
    on_dm = os.path.join(vol_on, "diffusion_models", "mounted_dm.safetensors")
    for p in (off_ckpt, on_ckpt, off_lora, on_lora, off_vae, on_vae, off_te, on_te, off_cn, on_cn, off_dm, on_dm):
        write_st(p)

    # Local symlinks inside healthy_root pointing to vol_off (must be excluded) vs vol_on (must be kept)
    os.symlink(off_ckpt, os.path.join(healthy_root, "checkpoints", "link_off_ckpt.safetensors"))
    os.symlink(on_ckpt, os.path.join(healthy_root, "checkpoints", "link_on_ckpt.safetensors"))
    os.symlink(off_lora, os.path.join(healthy_root, "loras", "link_off_lora.safetensors"))
    os.symlink(on_lora, os.path.join(healthy_root, "loras", "link_on_lora.safetensors"))
    os.symlink(os.path.join(vol_off, "loras"), os.path.join(healthy_root, "loras", "link_off_dir"))
    os.symlink(off_vae, os.path.join(healthy_root, "vaes", "link_off_vae.safetensors"))
    os.symlink(on_vae, os.path.join(healthy_root, "vaes", "link_on_vae.safetensors"))
    os.symlink(off_te, os.path.join(healthy_root, "tes", "link_off_te.safetensors"))
    os.symlink(on_te, os.path.join(healthy_root, "tes", "link_on_te.safetensors"))
    os.symlink(off_cn, os.path.join(healthy_root, "controlnet", "link_off_cn.safetensors"))
    os.symlink(on_cn, os.path.join(healthy_root, "controlnet", "link_on_cn.safetensors"))
    os.symlink(off_dm, os.path.join(healthy_root, "diffusion_models", "link_off_dm.safetensors"))
    os.symlink(on_dm, os.path.join(healthy_root, "diffusion_models", "link_on_dm.safetensors"))
    alias_off_vol = os.path.join(data, "alias_vol_off")
    os.symlink(vol_off, alias_off_vol)

    model_dirs.invalidate_probe_cache()
    with mock.patch.object(model_dirs, "_FSTAB_MOUNTPOINTS_OVERRIDE", [vol_off, vol_on]), \
         mock.patch.object(model_dirs, "_ACTIVE_MOUNTS_OVERRIDE", [vol_on]):
        # Unmounted fstab refused for write/create both directly and via local symlink alias
        off_out_err = _raises(FileNotFoundError, lambda: model_dirs.validate_output_dir(os.path.join(vol_off, "new_out"), create=True))
        alias_out_err = _raises(FileNotFoundError, lambda: model_dirs.validate_output_dir(os.path.join(alias_off_vol, "new_out"), create=True))
        off_not_created = not os.path.exists(os.path.join(vol_off, "new_out"))

        # Mounted fstab allows legitimate new subdir creation
        on_out = os.path.join(vol_on, "new_out")
        on_out_st = model_dirs.validate_output_dir(on_out, create=True)
        on_created = on_out_st.ok and os.path.isdir(on_out)

        # Direct --ckpt & --vae-path on unmounted fstab rejected, healthy mounted chosen
        with mock.patch.object(shared.cmd_opts, "ckpt", off_ckpt), \
             mock.patch.object(shared.cmd_opts, "vae_path", off_vae), \
             mock.patch.dict(shared.opts.data, {
                 "dit_checkpoints": False,
                 "extra_ckpt_dirs": f"{os.path.join(vol_off, 'checkpoints')}\n{os.path.join(healthy_root, 'checkpoints')}",
                 "extra_lora_dirs": f"{os.path.join(vol_off, 'loras')}\n{os.path.join(healthy_root, 'loras')}",
                 "extra_vae_dirs": f"{os.path.join(vol_off, 'vaes')}\n{os.path.join(healthy_root, 'vaes')}",
                 "extra_text_encoders_dirs": f"{os.path.join(vol_off, 'tes')}\n{os.path.join(healthy_root, 'tes')}",
                 "extra_diffusion_models_dirs": f"{os.path.join(vol_off, 'diffusion_models')}\n{os.path.join(healthy_root, 'diffusion_models')}",
                 "control_net_models_path": f"{os.path.join(vol_off, 'controlnet')}\n{os.path.join(healthy_root, 'controlnet')}",
             }):
            sd_models.list_models()
            lora_networks.list_available_networks()
            sd_vae.refresh_vae_list()
            sd_text_encoder.list_text_encoders()
            cn_state.update_controlnet_filenames()
            idx_files = model_index.files([os.path.join(healthy_root, "diffusion_models")])
            vae_res_off = sd_vae.resolve_vae(on_ckpt)

        ckpt_names = {os.path.basename(v.filename) for v in sd_models.checkpoints_list.values()}
        lora_names = set(lora_networks.available_networks.keys())
        vae_names = set(sd_vae.vae_dict.keys())
        te_names = {o.model_name for o in sd_text_encoder.text_encoder_options if getattr(o, "model_name", None)}
        cn_files = {os.path.basename(v) for v in cn_state.controlnet_filename_dict.values()}
        idx_basenames = {os.path.basename(v[0]) for v in idx_files.values()}

        # Direct reads of residual files on unmounted fstab fail live (direct + via symlink) while mounted succeeds
        read_off_ckpt_msg = ""
        try:
            sd_models.read_state_dict(off_ckpt, map_location="cpu")
        except FileNotFoundError as exc:
            read_off_ckpt_msg = str(exc)
        read_off_ckpt_fail = "Cannot read checkpoint" in read_off_ckpt_msg
        read_link_off_ckpt_fail = _raises(FileNotFoundError, lambda: sd_models.read_state_dict(os.path.join(healthy_root, "checkpoints", "link_off_ckpt.safetensors"), map_location="cpu"))
        read_off_vae_fail = _raises(FileNotFoundError, lambda: sd_vae.load_vae_dict(off_vae, map_location="cpu"))
        read_off_lora_fail = _raises(FileNotFoundError, lambda: lora_networks.load_lora_state_dict(off_lora))
        read_on_ckpt_ok = float(sd_models.read_state_dict(on_ckpt, map_location="cpu")["test.weight"].sum()) == 120.0
        read_on_lora_ok = float(lora_networks.load_lora_state_dict(on_lora)["test.weight"].sum()) == 120.0

    checks["unmounted fstab with residual files rejected across all scanners, symlinks, --ckpt/--vae-path, and direct reads while mounted works"] = (
        off_out_err
        and alias_out_err
        and off_not_created
        and on_created
        and "residual_ckpt.safetensors" not in ckpt_names
        and "link_off_ckpt.safetensors" not in ckpt_names
        and "link_on_ckpt.safetensors" in ckpt_names
        and "residual_lora" not in lora_names
        and "link_off_lora" not in lora_names
        and "link_on_lora" in lora_names
        and "residual_vae.safetensors" not in vae_names
        and "link_off_vae.safetensors" not in vae_names
        and "link_on_vae.safetensors" in vae_names
        and "residual_te" not in te_names
        and "link_off_te" not in te_names
        and "link_on_te" in te_names
        and "residual_cn.safetensors" not in cn_files
        and "link_off_cn.safetensors" not in cn_files
        and "link_on_cn.safetensors" in cn_files
        and "residual_dm.safetensors" not in idx_basenames
        and "link_off_dm.safetensors" not in idx_basenames
        and "link_on_dm.safetensors" in idx_basenames
        and not vae_res_off.resolved
        and read_off_ckpt_fail
        and read_link_off_ckpt_fail
        and read_off_vae_fail
        and read_off_lora_fail
        and read_on_ckpt_ok
        and read_on_lora_ok
    )

    # 3. Stale positive write cache & cleanup_tmpdr after unmount
    tmp_vol = os.path.join(data, "tmp_vol")
    os.makedirs(tmp_vol, exist_ok=True)
    residual_png = os.path.join(tmp_vol, "keep.png")
    with open(residual_png, "wb") as fh:
        fh.write(b"png")

    with mock.patch.object(model_dirs, "_FSTAB_MOUNTPOINTS_OVERRIDE", [tmp_vol]), \
         mock.patch.object(model_dirs, "_ACTIVE_MOUNTS_OVERRIDE", [tmp_vol]):
        st_w_before = model_dirs.validate_output_dir(tmp_vol, create=False)
        st_r_before = model_dirs.probe_path(tmp_vol, check_write=False)

    with mock.patch.object(model_dirs, "_FSTAB_MOUNTPOINTS_OVERRIDE", [tmp_vol]), \
         mock.patch.object(model_dirs, "_ACTIVE_MOUNTS_OVERRIDE", []):
        st_w_after = model_dirs.probe_path(tmp_vol, check_write=True)
        create_after_fail = _raises(FileNotFoundError, lambda: model_dirs.validate_output_dir(os.path.join(tmp_vol, "sub"), create=True))
        with mock.patch.dict(shared.opts.data, {"temp_dir": tmp_vol}):
            ui_tempdir.cleanup_tmpdr(user_dir=True)
        still_present = os.path.isfile(residual_png)

    checks["unmount immediately invalidates write validation and prevents cleanup_tmpdr from deleting residual files"] = (
        st_w_before.ok
        and st_r_before.ok
        and not st_w_after.ok
        and st_w_after.code == "unmounted"
        and create_after_fail
        and not os.path.exists(os.path.join(tmp_vol, "sub"))
        and still_present
    )

    # 4. ControlNet ESTALE/broken child inside healthy folder does not abort catalog + all 12 extra_*_dirs never makedirs missing
    cn_healthy = os.path.join(data, "cn_healthy")
    cn_bad_sub = os.path.join(cn_healthy, "bad_sub")
    os.makedirs(cn_bad_sub, exist_ok=True)
    good_cn = os.path.join(cn_healthy, "good_cn.safetensors")
    write_st(good_cn)
    os.symlink(os.path.join(data, "does_not_exist_cn.safetensors"), os.path.join(cn_healthy, "broken_cn.safetensors"))

    def _cn_estale_scandir(p):
        if os.path.normpath(p) == os.path.normpath(cn_bad_sub):
            raise OSError(errno.ESTALE, "Stale file handle")
        return orig_scandir(p)

    with mock.patch.object(os, "scandir", side_effect=_cn_estale_scandir), \
         mock.patch.dict(shared.opts.data, {"control_net_models_path": cn_healthy}):
        cn_state.update_controlnet_filenames()
    cn_survived = any(os.path.basename(v) == "good_cn.safetensors" for v in cn_state.controlnet_filename_dict.values())

    missing_root_12 = os.path.join(data, "offline_12_roles")
    role_opts_patch = {k: os.path.join(missing_root_12, k) for k in model_dirs.ROLE_EXTRA_OPTS.values()}
    with mock.patch.dict(shared.opts.data, role_opts_patch):
        idx_roots = model_index.roots()
    roles_no_mkdir = (not os.path.exists(missing_root_12)) and all(missing_root_12 not in r for r in idx_roots)
    checks["ControlNet survives ESTALE subdir/broken symlink and all 12 extra_*_dirs skip offline roots without mkdir"] = (
        cn_survived and roles_no_mkdir
    )

    # 5. EACCES (0555), broken symlink, symlink loop (ELOOP), file-as-dir across ALL write targets + statvfs edge cases
    forbidden = os.path.join(data, "ro_0555")
    os.makedirs(forbidden, exist_ok=True)
    os.chmod(forbidden, 0o555)
    file_not_dir = os.path.join(data, "regular_file")
    with open(file_not_dir, "w", encoding="utf-8") as fh:
        fh.write("x")
    broken_lnk = os.path.join(data, "broken_lnk")
    os.symlink(os.path.join(data, "nowhere_target"), broken_lnk)
    loop_a = os.path.join(data, "loop_a")
    loop_b = os.path.join(data, "loop_b")
    os.symlink(loop_b, loop_a)
    os.symlink(loop_a, loop_b)

    im = Image.new("RGB", (16, 16), "white")
    try:
        eloop_st = model_dirs.probe_path(loop_a, check_write=False)
        setup_perm_ok = False
        with mock.patch.object(sd_models, "model_path", os.path.join(forbidden, "Stable-diffusion")):
            setup_perm_ok = _raises(PermissionError, sd_models.setup_model)

        write_matrix_ok = True
        for bad_base, expected_exc in (
            (forbidden, PermissionError),
            (broken_lnk, FileNotFoundError),
            (file_not_dir, NotADirectoryError),
        ):
            tgt = os.path.join(bad_base, "sub")
            write_matrix_ok &= _raises(expected_exc, lambda t=tgt: images.save_image(im, t, "", seed=1, prompt="p", forced_filename="x", save_to_dirs=False))
            write_matrix_ok &= _raises(expected_exc, lambda t=tgt: media.next_sample_stem(types.SimpleNamespace(outpath_samples=t), im, 1, "p", ext=".mp4"))
            with mock.patch.dict(shared.opts.data, {"temp_dir": tgt}):
                write_matrix_ok &= _raises(expected_exc, ui_tempdir.on_tmpdir_changed)
            write_matrix_ok &= _raises(expected_exc, lambda t=tgt: mesh_export.resolve_3d_outdir(t, create=True))
            with mock.patch.object(cache, "cache_dir", tgt):
                write_matrix_ok &= _raises(expected_exc, lambda: cache.make_cache("models"))
            write_matrix_ok &= _raises(expected_exc, lambda t=tgt: user_presets.save_presets({}, t))
            with mock.patch.dict(shared.opts.data, {"outdir_save": tgt}):
                write_matrix_ok &= _raises(expected_exc, lambda: ui_common.save_files('{"infotexts": [""], "index_of_first_image": 0}', [im], False, 0))

        # safe_statvfs_namemax + _is_writable_dir compatibility with SimpleNamespace(f_namemax=24) & ENOSYS
        with mock.patch.object(model_dirs._OS, "statvfs", side_effect=OSError(errno.ENOSYS, "not implemented")):
            namemax_fallback = model_dirs.safe_statvfs_namemax(probe_dir, default=255) == 255
        with mock.patch.object(model_dirs._OS, "statvfs", return_value=types.SimpleNamespace(f_namemax=24)):
            st_ns = model_dirs.probe_path(probe_dir, check_write=True, force_refresh=True)
            namemax_ns_ok = st_ns.ok and model_dirs.safe_statvfs_namemax(probe_dir) == 24
        broken_intact = os.path.islink(broken_lnk) and not os.path.exists(broken_lnk)
    finally:
        os.chmod(forbidden, 0o755)

    checks["0555/broken-symlink/ELOOP/file-as-dir rejected cleanly across all write targets and statvfs fallbacks work"] = (
        not eloop_st.ok
        and eloop_st.code == "broken_symlink"
        and setup_perm_ok
        and write_matrix_ok
        and namemax_fallback
        and namemax_ns_ok
        and broken_intact
    )

    # 6. Pre-generation output validation fails fast when saving enabled, does NOT block when saving disabled
    with mock.patch.object(model_dirs, "_FSTAB_MOUNTPOINTS_OVERRIDE", [vol_off]), \
         mock.patch.object(model_dirs, "_ACTIVE_MOUNTS_OVERRIDE", []):
        off_out_dir = os.path.join(vol_off, "samples")

        p_save_on = types.SimpleNamespace(
            scripts=None,
            override_settings={},
            outpath_samples=off_out_dir,
            outpath_grids=off_out_dir,
            do_not_save_samples=False,
            do_not_save_grid=True,
            batch_size=1,
            n_iter=1,
            save_samples=lambda: True,
        )
        p_save_off = types.SimpleNamespace(
            scripts=None,
            override_settings={"samples_save": False, "grid_save": False},
            outpath_samples=off_out_dir,
            outpath_grids=off_out_dir,
            do_not_save_samples=True,
            do_not_save_grid=True,
            batch_size=1,
            n_iter=1,
            save_samples=lambda: False,
        )
        proc_blocks_when_saving = _raises(FileNotFoundError, lambda: processing._validate_processing_output_dirs(p_save_on))
        # When saving is disabled, validation must not raise
        processing._validate_processing_output_dirs(p_save_off)
        proc_allows_no_save = True

        # Extras run_postprocessing fails fast when save_output=True, skips output check when save_output=False
        extras_blocks = False
        with mock.patch.object(postprocessing.devices, "torch_gc", side_effect=AssertionError("should fail before torch_gc")):
            extras_blocks = _raises(
                FileNotFoundError,
                lambda: postprocessing.run_postprocessing(2, None, [], "", off_out_dir, False, save_output=True),
            )
        extras_no_save_called_gc = False
        with mock.patch.object(postprocessing.devices, "torch_gc", side_effect=RuntimeError("reached_gc")):
            extras_no_save_called_gc = _raises(
                RuntimeError,
                lambda: postprocessing.run_postprocessing(2, None, [], "", off_out_dir, False, save_output=False),
            )

        # All 4 3D tools fail fast before resolve_3d_model when outdir is unmounted
        td_blocks_all = True
        with mock.patch.object(three_d_tools, "resolve_3d_model", side_effect=AssertionError("should fail before resolve_3d_model")):
            td_blocks_all &= _raises(FileNotFoundError, lambda: three_d_tools.run_hunyuan3d(im, outdir=off_out_dir))
            td_blocks_all &= _raises(FileNotFoundError, lambda: three_d_tools.run_trellis2(im, outdir=off_out_dir))
            td_blocks_all &= _raises(FileNotFoundError, lambda: three_d_tools.run_triposplat(im, outdir=off_out_dir))
            td_blocks_all &= _raises(FileNotFoundError, lambda: three_d_tools.run_sv3d(im, outdir=off_out_dir))

    checks["pre-generation output checks fail fast when saving is enabled and never block when saving is disabled"] = (
        proc_blocks_when_saving
        and proc_allows_no_save
        and extras_blocks
        and extras_no_save_called_gc
        and td_blocks_all
    )

    # 7. Reconnection & disconnection lifecycle + surprise auto-download guard + API 422 overrides
    dyn_lora_dir = os.path.join(data, "dyn_loras")
    os.makedirs(dyn_lora_dir, exist_ok=True)
    stay_lora = os.path.join(dyn_lora_dir, "stay.safetensors")
    temp_lora = os.path.join(dyn_lora_dir, "temp_usb.safetensors")
    write_st(stay_lora)
    with mock.patch.dict(shared.opts.data, {"extra_lora_dirs": dyn_lora_dir}):
        shared_items.refresh_extra_lora_dirs()
        before_add = set(lora_networks.available_networks.keys())
        write_st(temp_lora)
        shared_items.refresh_extra_lora_dirs()
        after_add = set(lora_networks.available_networks.keys())
        os.remove(temp_lora)
        mid_fail = _raises(FileNotFoundError, lambda: lora_networks.load_lora_state_dict(temp_lora))
        shared_items.refresh_extra_lora_dirs()
        after_drop = set(lora_networks.available_networks.keys())

    # Surprise auto-download guard: offline configured ckpt dir suppresses download; clean install keeps it
    with mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(sd_models, "model_path", os.path.join(data, "empty_ckpts")), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=OSError("mock_dl")) as dl_mock:
        os.makedirs(sd_models.model_path, exist_ok=True)
        with mock.patch.dict(shared.opts.data, {"dit_checkpoints": False, "extra_ckpt_dirs": os.path.join(data, "offline_ckpt_drive"), "sd_model_checkpoint": "missing_selected.safetensors"}):
            sd_models.list_models()
            dl_calls_offline = dl_mock.call_count
            kept_selection = shared.opts.data.get("sd_model_checkpoint") == "missing_selected.safetensors"
        with mock.patch.dict(shared.opts.data, {"dit_checkpoints": False, "extra_ckpt_dirs": "", "extra_diffusion_models_dirs": ""}):
            sd_models.list_models()
            dl_calls_clean = dl_mock.call_count

    # API 422 overrides preserved
    api_422_ok = True
    for key in ("sd_model_checkpoint", "sd_text_encoder", "sd_vae"):
        req = api_models.StableDiffusionTxt2ImgProcessingAPI(override_settings={key: "definitely-missing-override.safetensors"})
        try:
            api.validate_family_request(req)
            api_422_ok = False
        except Exception as exc:
            api_422_ok &= getattr(exc, "status_code", None) == 422

    checks["reconnection/disconnection lifecycle, auto-download guard, setting preservation, and API 422 overrides"] = (
        "stay" in before_add
        and "temp_usb" not in before_add
        and "temp_usb" in after_add
        and mid_fail
        and "temp_usb" not in after_drop
        and dl_calls_offline == 0
        and kept_selection
        and dl_calls_clean == 1
        and api_422_ok
    )

    # 8. Cross-platform syntax, $VAR expansion, foreign cache_file/save_glb rejection before abspath, zero MainThread realpath
    unc = r"\\server\share\Carpeta con espacios\LoRA"
    letter = r"Z:\Carpeta con espacios\LoRA"
    smb = "smb://server/share/LoRA"
    dbl_slash = "//server/share/LoRA"

    posix_ok = (
        model_dirs.parse_extra_dirs(unc) == [unc]
        and paths_internal.normalized_filepath(unc) == unc
        and model_dirs.probe_path(unc).code == "windows_path_on_posix"
        and model_dirs.parse_extra_dirs(letter) == [letter]
        and paths_internal.normalized_filepath(letter) == letter
        and model_dirs.probe_path(letter).code == "windows_path_on_posix"
        and model_dirs.parse_extra_dirs(smb) == [smb]
        and paths_internal.normalized_filepath(smb) == smb
        and model_dirs.probe_path(smb).code == "unsupported_uri"
        and model_dirs.parse_extra_dirs(dbl_slash) == [dbl_slash]
        and model_dirs.probe_path(dbl_slash).code == "windows_path_on_posix"
    )
    with mock.patch.dict(os.environ, {"DEMO_SHARE": "smb://nas.invalid/share", "DEMO_WIN": r"\\srv\share"}):
        env_smb = model_dirs.probe_path("$DEMO_SHARE/subdir", check_write=True)
        env_win = model_dirs.probe_path(r"$DEMO_WIN\sub", check_write=True)
    env_ok = (
        not env_smb.ok
        and env_smb.code == "unsupported_uri"
        and env_smb.normalized == "smb://nas.invalid/share/subdir"
        and not env_win.ok
        and env_win.code == "windows_path_on_posix"
    )
    with mock.patch.object(model_dirs, "os", types.SimpleNamespace(path=ntpath)):
        nt_parsed = model_dirs.parse_extra_dirs(f'"{unc}"\n{letter}\n{unc}')
    nt_ok = nt_parsed == [unc, letter] and all(PureWindowsPath(x).is_absolute() for x in nt_parsed)

    # Foreign cache_file and save_glb must NOT create local dirs/files under cwd
    foreign_cwd = os.path.join(data, "foreign_cwd")
    os.makedirs(foreign_cwd, exist_ok=True)
    prev_cwd = os.getcwd()
    try:
        os.chdir(foreign_cwd)
        for bad_target in ("smb://nas.invalid/share/model_index.json", r"\\srv\share\model_index.json", r"Z:\cache\model_index.json"):
            model_index.index(root_list=[os.path.join(healthy_root, "diffusion_models")], cache_file=bad_target)
        glb_rejects = all(
            _raises(OSError, lambda p=bp: mesh_export.save_glb(torch.zeros((3, 3)), torch.tensor([[0, 1, 2]]), p))
            for bp in ("smb://nas.invalid/share/out.glb", r"\\srv\share\out.glb", r"Z:\out\out.glb")
        )
        foreign_no_stray = os.listdir(foreign_cwd) == []
    finally:
        os.chdir(prev_cwd)

    # Zero MainThread os.path.realpath in parse_extra_dirs and collect_configured_output_dirs
    orig_realpath = os.path.realpath

    def _no_mainthread_realpath(p):
        if threading.current_thread() is threading.main_thread():
            raise AssertionError(f"realpath called on MainThread for {p!r}")
        return orig_realpath(p)

    with mock.patch.object(model_dirs, "_FSTAB_MOUNTPOINTS_OVERRIDE", [vol_off, vol_on]), \
         mock.patch.object(model_dirs, "_ACTIVE_MOUNTS_OVERRIDE", [vol_on]), \
         mock.patch.dict(shared.opts.data, {
             "outdir_samples": os.path.join(vol_on, "new_out"),
             "outdir_txt2img_samples": os.path.join(vol_off, "inactive"),
             "temp_dir": "smb://nas.invalid/tmp",
         }), \
         mock.patch.object(os.path, "realpath", side_effect=_no_mainthread_realpath):
        parsed_no_rp = model_dirs.parse_extra_dirs(f"{probe_dir}\n{vol_off}")
        out_dirs = ui_tempdir.collect_configured_output_dirs()
    no_mainthread_rp = (
        len(parsed_no_rp) == 2
        and os.path.abspath(os.path.join(vol_on, "new_out")) in out_dirs
        and all(vol_off not in p for p in out_dirs)
        and all("smb:" not in p for p in out_dirs)
    )

    checks["cross-platform syntax, $VAR revalidation, foreign cache/GLB rejection, and zero MainThread realpath"] = (
        posix_ok and env_ok and nt_ok and glb_rejects and foreign_no_stray and no_mainthread_rp
    )

    # 9. Settings status HTML, legacy key distinction, explicit Refresh, and Apply Settings update
    toggle_dir = os.path.join(data, "toggle_dir")
    legacy_dir = os.path.join(data, "legacy_kohya")
    os.makedirs(legacy_dir, exist_ok=True)
    with mock.patch.dict(shared.opts.data, {
        "extra_lora_dirs": toggle_dir,
        "additional_networks_extra_lora_path": legacy_dir,
    }):
        html_missing = model_dirs.status_html(force_refresh=True)
        os.makedirs(toggle_dir, exist_ok=True)
        html_after_refresh = model_dirs.refresh_all_paths_and_status()
        legacy_still_present = shared.opts.data.get("additional_networks_extra_lora_path") == legacy_dir

    # Verify Apply Settings handler refreshes model_dirs_status on path change and skips on unrelated change
    from modules import extensions, scripts
    modelloader.load_upscalers()
    extensions.list_extensions()
    scripts.load_scripts()
    demo = ui.create_ui()
    submit_fn = None
    for dep in demo.fns.values():
        fn = getattr(dep, "fn", None)
        if getattr(fn, "__name__", "") == "_on_settings_submit":
            submit_fn = fn
            break
    apply_ok = False
    if submit_fn is not None:
        settings_ui = None
        # Find the UiSettings components aligned with opts.data_labels via demo submit inputs
        submit_dep = next(d for d in demo.fns.values() if getattr(getattr(d, "fn", None), "__name__", "") == "_on_settings_submit")
        comp_vals = []
        keys_list = list(shared.opts.data_labels.keys())
        for k in keys_list:
            comp_vals.append(ui_settings.to_ui_value(k, shared.opts.data.get(k, shared.opts.data_labels[k].default)))
        idx_lora = keys_list.index("extra_lora_dirs")
        new_path_on_apply = os.path.join(data, "added_on_apply")
        with mock.patch.object(shared.opts, "save"):
            # Unrelated submit (no changes) -> status output is gr.skip()
            res_same = submit_fn(None, *comp_vals)
            comp_vals[idx_lora] = new_path_on_apply
            res_changed = submit_fn(None, *comp_vals)
        apply_ok = (
            len(res_same) == 4
            and res_same[3] == gr.skip()
            and len(res_changed) == 4
            and isinstance(res_changed[3], str)
            and new_path_on_apply in res_changed[3]
        )

    checks["Settings status HTML distinguishes legacy keys, updates on Refresh and Apply Settings without extra reloads"] = (
        "Missing" in html_missing
        and "Legacy / inactive config keys" in html_missing
        and "additional_networks_extra_lora_path" in html_missing
        and ">OK<" in html_after_refresh
        and legacy_still_present
        and apply_ok
    )

    # 10. Subprocess checks: CLI --controlnet-dir / --controlnet-preprocessor-models-dir smb:// + --hide-ui-dir-config
    checks["CLI ControlNet URI flags preserve smb:// without mkdir and --hide-ui-dir-config hides status & refresh with zero leak"] = (
        check_cli_uri_and_hide_dir_config(data)
    )

    # 11. Instant missing->ok discovery, stale ok eviction after rename+force_refresh, and disconnected cache dir LoRA resilience
    ephemeral_dir = os.path.join(data, "ephemeral_dir")
    ephemeral_renamed = os.path.join(data, "ephemeral_dir_renamed")
    st_before_create = model_dirs.probe_path(ephemeral_dir, check_write=False)
    os.makedirs(ephemeral_dir, exist_ok=True)
    st_after_create = model_dirs.probe_path(ephemeral_dir, check_write=False)
    os.rename(ephemeral_dir, ephemeral_renamed)
    st_after_rename_forced = model_dirs.probe_path(ephemeral_dir, check_write=False, force_refresh=True)
    st_after_rename_normal = model_dirs.probe_path(ephemeral_dir, check_write=False)

    cache_off_vol = os.path.join(data, "cache_off_vol")
    os.makedirs(cache_off_vol, exist_ok=True)
    lora_healthy_dir = os.path.join(data, "lora_cache_drop_ok")
    lora_healthy_file = os.path.join(lora_healthy_dir, "survives_cache_drop.safetensors")
    write_st(lora_healthy_file)
    orig_caches = dict(cache.caches)
    try:
        cache.caches.clear()
        with mock.patch.object(model_dirs, "_FSTAB_MOUNTPOINTS_OVERRIDE", [cache_off_vol]), \
             mock.patch.object(model_dirs, "_ACTIVE_MOUNTS_OVERRIDE", []), \
             mock.patch.object(cache, "cache_dir", os.path.join(cache_off_vol, "cache")), \
             mock.patch.dict(shared.opts.data, {"extra_lora_dirs": lora_healthy_dir}):
            lora_networks.list_available_networks()
            lora_found_with_dead_cache = "survives_cache_drop" in lora_networks.available_networks
            if lora_found_with_dead_cache:
                lora_networks.available_networks["survives_cache_drop"].read_hash()
            read_hash_ok = lora_found_with_dead_cache and bool(lora_networks.available_networks["survives_cache_drop"].hash)
            no_fallback_cache_dir = not os.path.exists(os.path.join(cache_off_vol, "cache"))
    finally:
        cache.caches.clear()
        cache.caches.update(orig_caches)

    checks["missing probe is not cached, force_refresh evicts stale ok, and disconnected cache dir still lists & hashes healthy LoRAs"] = (
        st_before_create.code == "missing"
        and st_after_create.ok
        and st_after_rename_forced.code == "missing"
        and st_after_rename_normal.code == "missing"
        and lora_found_with_dead_cache
        and read_hash_ok
        and no_fallback_cache_dir
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--skip-load-model-at-start",
            "--no-download-sd-model",
            "--data-dir",
            data,
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        for ext in ("Lora", "forge_legacy_preprocessors", "sd_forge_controlnet"):
            ext_p = os.path.join(ROOT, "extensions-builtin", ext)
            if ext_p not in sys.path:
                sys.path.insert(0, ext_p)
        checks = run_all_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_path_resilience():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
