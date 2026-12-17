import concurrent.futures
import errno
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_st(path, tensors=None, metadata=None):
    import torch
    import safetensors.torch

    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tensors is None:
        tensors = {"test.weight": torch.arange(16).reshape(4, 4).float()}
    safetensors.torch.save_file(tensors, path, metadata=metadata)


def _raises(exc_types, fn):
    try:
        fn()
    except exc_types:
        return True
    except Exception:
        return False
    return False


def run_all_checks(data):
    import lora as lora_facade
    import network as lora_network
    import networks as lora_networks
    import scripts.lora_script as lora_script
    import lib_controlnet.api as cn_api
    import lib_controlnet.global_state as cn_state
    import scripts.controlnet as cn_script
    from fastapi import FastAPI
    from modules import (
        catalog_scan,
        model_dirs,
        modelloader,
        sd_models,
        sd_text_encoder,
        sd_vae,
        shared,
        shared_items,
        ui_extra_networks,
    )
    from modules.api.api import Api
    from modules_forge import forge_loader, lora_hooks, model_index, role_loader

    checks = {}
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()

    # ------------------------------------------------------------------
    # 1. Bounded per-origin concurrency, healthy queue vs deadlocked pool,
    #    dedup/coalescing, late discard, and concurrent ext_filter isolation
    # ------------------------------------------------------------------
    cap = catalog_scan.pool_stats()["max_workers"]
    assert 1 <= cap <= 32

    # 1a. 10 healthy progressing origins on 8 workers (> stall_timeout total wall time) -> 10/10 ok
    catalog_scan.reset_all_state()
    burst_paths = [f"/tmp/b3_burst/{i}" for i in range(cap + 2)]

    def _burst_worker(p, hb, g):
        if p not in burst_paths[-2:]:
            for _ in range(12):
                time.sleep(0.025)
                hb()
        return catalog_scan.OriginScanResult("burst", p, "ok", (p,), g)

    burst_res = catalog_scan.scan_origins("burst", burst_paths, _burst_worker, stall_timeout=0.18)
    burst_ok = (
        [r.status for r in burst_res] == ["ok"] * (cap + 2)
        and not catalog_scan.has_unhealthy_origins("burst")
    )

    # 1b. 6 simultaneous callers on same origin coalesce onto 1 worker; hung origin never duplicates worker & discards late result
    catalog_scan.reset_all_state()
    bar6 = threading.Barrier(6)
    coal_workers = []

    def _coal_worker(p, hb, g):
        coal_workers.append(threading.current_thread().name)
        for _ in range(5):
            time.sleep(0.02)
            hb()
        return catalog_scan.OriginScanResult("coal", p, "ok", (p,), g)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        coal_vals = list(
            ex.map(
                lambda _: (
                    bar6.wait(3),
                    catalog_scan.scan_origins("coal", ["/tmp/b3_coal"], _coal_worker, stall_timeout=0.2)[0].status,
                )[1],
                range(6),
            )
        )
    coal_ok = len(coal_workers) == 1 and coal_vals == ["ok"] * 6

    stuck_gate = threading.Event()
    stuck_calls = []

    def _stuck_worker(p, hb, g):
        stuck_calls.append(threading.current_thread().name)
        stuck_gate.wait(4)
        return catalog_scan.OriginScanResult("stuck", p, "ok", (p,), g)

    try:
        r_first = catalog_scan.scan_origins("stuck", ["/tmp/b3_stuck"], _stuck_worker, stall_timeout=0.06)[0]
        r_dups = [
            catalog_scan.scan_origins("stuck", ["/tmp/b3_stuck"], _stuck_worker, stall_timeout=0.06)[0].status
            for _ in range(5)
        ]
        # Healthy sibling still succeeds immediately while /tmp/b3_stuck is blocked
        r_sib = catalog_scan.scan_origins(
            "stuck_sib",
            ["/tmp/b3_healthy_sib"],
            lambda p, hb, g: catalog_scan.OriginScanResult("stuck_sib", p, "ok", (p,), g),
            stall_timeout=0.2,
        )[0]
    finally:
        stuck_gate.set()
    time.sleep(0.06)
    stuck_health = [h for h in catalog_scan.get_origin_health("stuck") if h.origin == "/tmp/b3_stuck"]
    no_dup_and_discard_ok = (
        r_first.status == "timeout"
        and r_dups == ["timeout"] * 5
        and len(stuck_calls) == 1
        and r_sib.status == "ok"
        and len(stuck_health) == 1
        and stuck_health[0].status == "timeout"
        and not stuck_health[0].in_flight
    )

    # 1c. All workers genuinely deadlocked -> queued healthy origin fails bounded without poisoning _ORIGIN_HEALTH
    catalog_scan.reset_all_state()
    dead_gate = threading.Event()
    dead_origins = [f"/tmp/b3_dead/{i}" for i in range(cap)]
    healthy_queued = "/tmp/b3_healthy_queued"

    def _dead_worker(p, hb, g):
        if p == healthy_queued:
            return catalog_scan.OriginScanResult("starve", p, "ok", (p,), g)
        dead_gate.wait(5)
        return catalog_scan.OriginScanResult("starve", p, "ok", (p,), g)

    try:
        t0 = time.monotonic()
        starve_res = catalog_scan.scan_origins("starve", dead_origins + [healthy_queued], _dead_worker, stall_timeout=0.08)
        dt_starve = time.monotonic() - t0
        t_ff = time.monotonic()
        ff_res = catalog_scan.scan_origins("starve_ff", [healthy_queued], _dead_worker, stall_timeout=1.5)[0]
        dt_ff_ms = (time.monotonic() - t_ff) * 1000.0
        starve_ok = (
            dt_starve < 0.5
            and starve_res[-1].status == "timeout"
            and starve_res[-1].code == "pool_busy"
            and ff_res.code == "pool_busy"
            and dt_ff_ms < 50.0
            and catalog_scan.find_blocked_origin_for_path(healthy_queued + "/m.safetensors") is None
            and catalog_scan.get_origin_problem(healthy_queued) is None
            and catalog_scan.find_blocked_origin_for_path(dead_origins[0] + "/m.safetensors") is not None
        )
    finally:
        dead_gate.set()
    time.sleep(0.08)

    # 1d. Concurrent modelloader.load_models on same dir with different ext_filter must never cross-contaminate
    catalog_scan.reset_all_state()
    twin_dir = os.path.join(data, "twin_ext")
    os.makedirs(twin_dir, exist_ok=True)
    write_st(os.path.join(twin_dir, "clip.safetensors"))
    Path(os.path.join(twin_dir, "vae.pt")).write_bytes(b"pt")
    bar2 = threading.Barrier(2)

    def _load_ext(ext):
        bar2.wait(3)
        return [os.path.basename(p) for p in modelloader.load_models(twin_dir, ext_filter=[ext])]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_st = ex.submit(_load_ext, ".safetensors")
        f_pt = ex.submit(_load_ext, ".pt")
        got_st, got_pt = f_st.result(), f_pt.result()
    ext_iso_ok = got_st == ["clip.safetensors"] and got_pt == ["vae.pt"]

    checks["bounded concurrency, healthy queue vs deadlocked pool, dedup/discard, and ext_filter isolation"] = (
        burst_ok and coal_ok and no_dup_and_discard_ok and starve_ok and ext_iso_ok
    )

    # ------------------------------------------------------------------
    # 2. Stall-progress timeout across deep tree & Windows st_dev=0, st_ino=0
    # ------------------------------------------------------------------
    catalog_scan.reset_all_state()
    win_tree = os.path.join(data, "win_ino_zero")
    os.makedirs(os.path.join(win_tree, "sub1"), exist_ok=True)
    os.makedirs(os.path.join(win_tree, "sub2"), exist_ok=True)
    write_st(os.path.join(win_tree, "c.safetensors"))
    write_st(os.path.join(win_tree, "sub1", "a.safetensors"))
    write_st(os.path.join(win_tree, "sub2", "b.safetensors"))
    os.symlink(win_tree, os.path.join(win_tree, "sub1", "cycle_root"))

    orig_stat = os.stat
    orig_scandir = os.scandir

    class _ZeroStat:
        def __init__(self, st):
            self._st = st
            self.st_mode = st.st_mode
            self.st_dev = 0
            self.st_ino = 0
            self.st_size = st.st_size
            self.st_mtime = st.st_mtime

        def __getattr__(self, item):
            return getattr(self._st, item)

    class _ZeroEntry:
        def __init__(self, entry):
            self._e = entry
            self.name = entry.name
            self.path = entry.path

        def is_symlink(self):
            return self._e.is_symlink()

        def stat(self, follow_symlinks=True):
            return _ZeroStat(self._e.stat(follow_symlinks=follow_symlinks))

    class _ZeroScandir:
        def __init__(self, p):
            self._cm = orig_scandir(p)

        def __enter__(self):
            self._it = self._cm.__enter__()
            return self

        def __exit__(self, *a):
            return self._cm.__exit__(*a)

        def __iter__(self):
            return self

        def __next__(self):
            return _ZeroEntry(next(self._it))

    with mock.patch.object(catalog_scan._OS, "stat", side_effect=lambda p, *a, **k: _ZeroStat(orig_stat(p, *a, **k))), \
         mock.patch("os.scandir", side_effect=lambda p: _ZeroScandir(p)):
        win_items, win_errs = catalog_scan.walk_origin_files(win_tree, lambda: None, allowed_extensions=(".safetensors",))
    win_names = sorted(os.path.basename(p) for p in win_items)

    # Progressing recursive tree exceeding stall_timeout completes, while stalled subdir times out
    deep_tree = os.path.join(data, "deep_progress")
    for idx in range(8):
        write_st(os.path.join(deep_tree, f"d{idx}", f"m{idx}.safetensors"))

    def _slow_progress_scandir(p):
        time.sleep(0.025)
        return orig_scandir(p)

    with mock.patch("os.scandir", side_effect=_slow_progress_scandir):
        prog_res = catalog_scan.scan_file_origins(
            "deep_ok",
            [deep_tree],
            allowed_extensions=(".safetensors",),
            stall_timeout=0.09,
        )[0]

    sub_hang_gate = threading.Event()
    hang_dir = os.path.join(deep_tree, "d5")

    def _sub_hang_scandir(p):
        if os.path.abspath(p) == os.path.abspath(hang_dir):
            sub_hang_gate.wait(4)
        return orig_scandir(p)

    try:
        with mock.patch("os.scandir", side_effect=_sub_hang_scandir):
            hang_res = catalog_scan.scan_file_origins(
                "deep_hang",
                [deep_tree],
                allowed_extensions=(".safetensors",),
                stall_timeout=0.08,
            )[0]
    finally:
        sub_hang_gate.set()
    time.sleep(0.06)

    checks["recursive stall-progress timeout and Windows st_ino=0 traversal with symlink cycle protection"] = (
        win_names == ["a.safetensors", "b.safetensors", "c.safetensors"]
        and win_errs == []
        and prog_res.status == "ok"
        and len(prog_res.items) == 8
        and hang_res.status == "timeout"
    )

    # ------------------------------------------------------------------
    # 3. Atomic catalog snapshots, race-base monotonic publish guard,
    #    first-scan prune discard, and lora.py live facade compatibility
    # ------------------------------------------------------------------
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()

    ckpt_local = os.path.join(data, "ckpt_local")
    ckpt_nas = os.path.join(data, "ckpt_nas")
    ckpt_latest = os.path.join(data, "ckpt_latest")
    write_st(os.path.join(ckpt_local, "local.safetensors"))
    write_st(os.path.join(ckpt_nas, "nas.safetensors"))
    write_st(os.path.join(ckpt_latest, "latest.safetensors"))

    with mock.patch.object(sd_models, "model_path", ckpt_local), \
         mock.patch.dict(shared.opts.data, {"extra_ckpt_dirs": ckpt_nas, "dit_checkpoints": False}):
        sd_models.list_models()
        initial_titles = sorted(c.name_for_extra for c in sd_models.checkpoints_list.values())

        # Start slow scan 1 on [local, nas]; while mid-scan, verify live catalog is NEVER empty,
        # then change extra_ckpt_dirs to ckpt_latest and run fast scan 2, then release scan 1 -> scan 1 must NOT overwrite!
        scan1_entered = threading.Event()
        scan1_release = threading.Event()
        mid_observed = []

        orig_scandir2 = os.scandir

        def _pause_nas_scandir(p):
            if os.path.abspath(p) == os.path.abspath(ckpt_nas):
                scan1_entered.set()
                scan1_release.wait(4)
            return orig_scandir2(p)

        with mock.patch("os.scandir", side_effect=_pause_nas_scandir):
            t_scan1 = threading.Thread(target=sd_models.list_models)
            t_scan1.start()
            entered_ok = scan1_entered.wait(3)
            mid_observed = sorted(c.name_for_extra for c in sd_models.checkpoints_list.values())
            shared.opts.data["extra_ckpt_dirs"] = ckpt_latest
            sd_models.list_models()
            after_scan2 = sorted(c.name_for_extra for c in sd_models.checkpoints_list.values())
            scan1_release.set()
            t_scan1.join(4)
        after_scan1_late = sorted(c.name_for_extra for c in sd_models.checkpoints_list.values())
        aliases_after = sorted({c.name_for_extra for c in sd_models.checkpoint_aliases.values()})
        alisases_same = sd_models.checkpoint_alisases is sd_models.checkpoint_aliases

    # First-scan prune discards late result from _ORIGIN_HEALTH
    first_enter = threading.Event()
    first_rel = threading.Event()

    def _first_slow(p, hb, g):
        first_enter.set()
        first_rel.wait(3)
        return catalog_scan.OriginScanResult("first_prune", p, "ok", (p,), g)

    t_first = threading.Thread(
        target=lambda: catalog_scan.scan_origins("first_prune", ["/tmp/b3_first_rm"], _first_slow, stall_timeout=1.0)
    )
    t_first.start()
    first_enter.wait(2)
    catalog_scan.scan_origins(
        "first_prune",
        ["/tmp/b3_first_keep"],
        lambda p, hb, g: catalog_scan.OriginScanResult("first_prune", p, "ok", (p,), g),
        stall_timeout=1.0,
        prune_others=True,
    )
    first_rel.set()
    t_first.join(2)
    time.sleep(0.05)
    first_prune_ok = "/tmp/b3_first_rm" not in [h.origin for h in catalog_scan.get_origin_health("first_prune")]

    # lora.py facade stays strictly live across refreshes, empty removal, and set_hash()
    lora_d1 = os.path.join(data, "lora_f1")
    lora_d2 = os.path.join(data, "lora_f2")
    lora_empty = os.path.join(data, "lora_empty")
    os.makedirs(lora_empty, exist_ok=True)
    write_st(os.path.join(lora_d1, "alpha.safetensors"))
    write_st(os.path.join(lora_d2, "beta.safetensors"))

    with mock.patch.object(shared.cmd_opts, "lora_dir", lora_empty), \
         mock.patch.dict(shared.opts.data, {"extra_lora_dirs": lora_d1}):
        lora_facade.list_available_loras()
        f_ok_1 = (
            lora_facade.available_loras is lora_networks.available_networks
            and "alpha" in lora_facade.available_loras
        )
        shared.opts.data["extra_lora_dirs"] = lora_d2
        lora_facade.list_available_loras()
        f_ok_2 = (
            lora_facade.available_loras is lora_networks.available_networks
            and lora_facade.available_lora_aliases is lora_networks.available_network_aliases
            and lora_facade.available_lora_hash_lookup is lora_networks.available_network_hash_lookup
            and lora_facade.forbidden_lora_aliases is lora_networks.forbidden_network_aliases
            and list(lora_facade.available_loras.keys()) == ["beta"]
        )
        lora_networks.available_networks["beta"].set_hash("deadbeef12345678")
        f_ok_hash = (
            lora_facade.available_lora_hash_lookup is lora_networks.available_network_hash_lookup
            and "deadbeef1234" in lora_facade.available_lora_hash_lookup
        )
        shared.opts.data["extra_lora_dirs"] = ""
        lora_facade.list_available_loras()
        f_ok_empty = lora_facade.available_loras == {} and lora_networks.available_networks == {}

    checks["atomic snapshots, race-base monotonic publish guard, first-scan prune, and lora.py live facade"] = (
        initial_titles == ["local", "nas"]
        and entered_ok
        and mid_observed == ["local", "nas"]
        and after_scan2 == ["latest", "local"]
        and after_scan1_late == ["latest", "local"]
        and aliases_after == ["latest", "local"]
        and alisases_same
        and first_prune_ok
        and f_ok_1
        and f_ok_2
        and f_ok_hash
        and f_ok_empty
    )

    # ------------------------------------------------------------------
    # 4. Metadata open() timeout in workers (zero MainThread stall) &
    #    ESTALE vs cache/malformed distinction preserving network_error
    # ------------------------------------------------------------------
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()

    mf_good = os.path.join(data, "mf_good")
    mf_bad = os.path.join(data, "mf_bad")
    for sub in ("ckpt", "lora", "cn", "diff"):
        write_st(os.path.join(mf_good, sub, f"good_{sub}.safetensors"))
        write_st(os.path.join(mf_bad, sub, f"bad_{sub}.safetensors"))
    # Malformed safetensors LoRA (valid readable file, bad header) -> must stay in catalog without marking origin unhealthy
    malformed_dir = os.path.join(data, "mf_malformed_lora")
    os.makedirs(malformed_dir, exist_ok=True)
    Path(os.path.join(malformed_dir, "weird_header.safetensors")).write_bytes(b"NOT_A_SAFETENSORS_FILE")

    import builtins
    real_open = builtins.open

    def _estale_bad_open(file, *args, **kwargs):
        fstr = os.fspath(file) if isinstance(file, (str, os.PathLike)) else ""
        if fstr and os.path.abspath(fstr).startswith(os.path.abspath(mf_bad)):
            raise OSError(errno.ESTALE, "simulated ESTALE on file open", fstr)
        return real_open(file, *args, **kwargs)

    with mock.patch("builtins.open", side_effect=_estale_bad_open):
        with mock.patch.object(shared.cmd_opts, "lora_dir", os.path.join(mf_good, "lora")), \
             mock.patch.dict(shared.opts.data, {"extra_lora_dirs": os.path.join(mf_bad, "lora")}):
            lora_networks.list_available_networks()
            lora_fault_names = sorted(lora_networks.available_networks.keys())
            lora_fault_prob = catalog_scan.get_origin_problem(os.path.join(mf_bad, "lora"))

        with mock.patch.object(sd_models, "model_path", os.path.join(mf_good, "ckpt")), \
             mock.patch.dict(shared.opts.data, {"extra_ckpt_dirs": os.path.join(mf_bad, "ckpt"), "dit_checkpoints": False}):
            sd_models.list_models()
            ckpt_fault_names = sorted(c.name_for_extra for c in sd_models.checkpoints_list.values())
            ckpt_fault_prob = catalog_scan.get_origin_problem(os.path.join(mf_bad, "ckpt"))

        with mock.patch.object(cn_state, "controlnet_dir", os.path.join(mf_good, "cn")), \
             mock.patch.dict(shared.opts.data, {"control_net_models_path": os.path.join(mf_bad, "cn")}):
            cn_state.update_controlnet_filenames()
            cn_fault_names = [n for n in cn_state.controlnet_names if n != "None"]
            cn_fault_prob = catalog_scan.get_origin_problem(os.path.join(mf_bad, "cn"))

        idx_cache = os.path.join(data, "mf_index.json")
        idx_entries = model_index.index(
            root_list=[os.path.join(mf_good, "diff"), os.path.join(mf_bad, "diff")],
            cache_file=idx_cache,
        )
        idx_fault_names = sorted(os.path.basename(e["file"]) for e in idx_entries.values())
        idx_fault_prob = catalog_scan.get_origin_problem(os.path.join(mf_bad, "diff"))

    # Malformed LoRA header stays listed & healthy
    with mock.patch.object(shared.cmd_opts, "lora_dir", malformed_dir), \
         mock.patch.dict(shared.opts.data, {"extra_lora_dirs": ""}):
        lora_networks.list_available_networks()
        malformed_ok = (
            "weird_header" in lora_networks.available_networks
            and catalog_scan.get_origin_problem(malformed_dir) is None
        )

    # Paused open() in metadata reading must stay inside worker & time out at stall_timeout (not block MainThread)
    catalog_scan.reset_all_state()
    pause_gate = threading.Event()
    open_threads = []

    def _pause_bad_open(file, *args, **kwargs):
        fstr = os.fspath(file) if isinstance(file, (str, os.PathLike)) else ""
        if fstr and os.path.abspath(fstr).startswith(os.path.abspath(mf_bad)):
            open_threads.append(threading.current_thread().name)
            pause_gate.wait(3)
        return real_open(file, *args, **kwargs)

    try:
        with mock.patch.object(catalog_scan, "_STALL_TIMEOUT_OVERRIDE", 0.10), \
             mock.patch("builtins.open", side_effect=_pause_bad_open), \
             mock.patch.object(shared.cmd_opts, "lora_dir", os.path.join(mf_good, "lora")), \
             mock.patch.dict(shared.opts.data, {"extra_lora_dirs": os.path.join(mf_bad, "lora")}):
            t0 = time.monotonic()
            lora_networks.list_available_networks()
            dt_meta_pause = time.monotonic() - t0
            meta_pause_names = sorted(lora_networks.available_networks.keys())
    finally:
        pause_gate.set()
    time.sleep(0.06)

    meta_timeout_ok = (
        dt_meta_pause < 0.45
        and meta_pause_names == ["good_lora"]
        and bool(open_threads)
        and all(t != "MainThread" for t in open_threads)
    )

    checks["worker-bounded metadata open() timeout and ESTALE->network_error vs malformed header isolation"] = (
        lora_fault_names == ["good_lora"]
        and lora_fault_prob is not None and lora_fault_prob[0] == "network_error"
        and ckpt_fault_names == ["good_checkpoint" if False else "good_ckpt"]
        and ckpt_fault_prob is not None and ckpt_fault_prob[0] == "network_error"
        and len(cn_fault_names) == 1 and "good_cn" in cn_fault_names[0]
        and cn_fault_prob is not None and cn_fault_prob[0] == "network_error"
        and idx_fault_names == ["good_diff.safetensors"]
        and idx_fault_prob is not None and idx_fault_prob[0] == "network_error"
        and malformed_ok
        and meta_timeout_ok
    )

    # ------------------------------------------------------------------
    # 5. 0ms MainThread fail-fast on blocked origins (direct + symlinks),
    #    cross-scope invalidate preserves block, LRU cache rejection,
    #    subfolder ESTALE suppresses auto-download, select_checkpoint fallback
    # ------------------------------------------------------------------
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()

    blk_nas = os.path.join(data, "blk_nas")
    blk_good = os.path.join(data, "blk_good")
    os.makedirs(blk_nas, exist_ok=True)
    write_st(os.path.join(blk_nas, "nas_m.safetensors"))
    write_st(os.path.join(blk_good, "good_m.safetensors"))

    blk_gate = threading.Event()
    r_blk = catalog_scan.scan_origins(
        "blk_scope",
        [blk_nas],
        lambda p, hb, g: (blk_gate.wait(3), catalog_scan.OriginScanResult("blk_scope", p, "ok", (p,), g))[1],
        stall_timeout=0.06,
    )[0]
    assert r_blk.status == "timeout"

    sym_file = os.path.join(data, "sym_to_nas.safetensors")
    sym_dir = os.path.join(data, "sym_dir_to_nas")
    os.symlink(os.path.join(blk_nas, "nas_m.safetensors"), sym_file)
    os.symlink(blk_nas, sym_dir)

    lstat_hits = []
    orig_islink = catalog_scan._OS.path.islink

    def _slow_islink(p):
        lstat_hits.append(p)
        if os.path.abspath(p).startswith(os.path.abspath(blk_nas)):
            time.sleep(0.22)
        return orig_islink(p)

    with mock.patch.object(catalog_scan._OS.path, "islink", side_effect=_slow_islink):
        t1 = time.monotonic()
        direct_blk = _raises(TimeoutError, lambda: model_dirs.ensure_file_volume_available(os.path.join(blk_nas, "nas_m.safetensors")))
        dt_d = (time.monotonic() - t1) * 1000.0
        t2 = time.monotonic()
        symfile_blk = _raises(TimeoutError, lambda: model_dirs.ensure_file_volume_available(sym_file))
        dt_f = (time.monotonic() - t2) * 1000.0
        t3 = time.monotonic()
        symdir_blk = _raises(TimeoutError, lambda: model_dirs.ensure_file_volume_available(os.path.join(sym_dir, "nas_m.safetensors")))
        dt_dir = (time.monotonic() - t3) * 1000.0

    # Release hung syscall, call unrelated invalidate_probe_cache -> block MUST persist!
    blk_gate.set()
    time.sleep(0.06)
    model_dirs.invalidate_probe_cache()
    persists_after_inval = catalog_scan.find_blocked_origin_for_path(os.path.join(blk_nas, "nas_m.safetensors")) is not None

    # Hot LRU caches must STILL reject blocked origin!
    nas_file = os.path.join(blk_nas, "nas_m.safetensors")
    with lora_hooks._lora_cache_lock:
        lora_hooks._lora_state_dict_cache[(nas_file, 1.0)] = {"cached": 1}
    lora_lru_blocked = _raises(TimeoutError, lambda: lora_hooks.load_lora_state_dict_cached(nas_file))
    with lora_hooks._lora_cache_lock:
        lora_lru_evicted = not any(k[0] == nas_file for k in lora_hooks._lora_state_dict_cache)

    sd_vae.checkpoints_loaded[nas_file] = {"cached_vae": 1}
    vae_lru_blocked = _raises(TimeoutError, lambda: sd_vae.load_vae(types.SimpleNamespace(), vae_file=nas_file))
    sd_vae.checkpoints_loaded.pop(nas_file, None)

    cn_lru_blocked = _raises(TimeoutError, lambda: cn_script.load_control_model(nas_file, None))
    ckpt_read_blocked = _raises(TimeoutError, lambda: sd_models.read_state_dict(nas_file))
    forge_read_blocked = _raises(TimeoutError, lambda: forge_loader._reload_checkpoint_unet(nas_file, {}))
    role_read_blocked = _raises(TimeoutError, lambda: role_loader.load_vae(nas_file))

    # Subfolder ESTALE in extra_ckpt_dirs suppresses NoobAI-XL auto-download while clean empty dir preserves it
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()
    empty_local = os.path.join(data, "empty_local_ckpts")
    estale_extra = os.path.join(data, "estale_extra_ckpts")
    estale_child = os.path.join(estale_extra, "child")
    os.makedirs(empty_local, exist_ok=True)
    os.makedirs(estale_child, exist_ok=True)
    write_st(os.path.join(estale_child, "remote_only.safetensors"))

    def _estale_child_scandir(p):
        if os.path.abspath(p) == os.path.abspath(estale_child):
            raise OSError(errno.ESTALE, "simulated ESTALE subfolder", p)
        return orig_scandir(p)

    dl_calls_estale = []
    with mock.patch.object(sd_models, "model_path", empty_local), \
         mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=lambda *a, **k: dl_calls_estale.append(a) or ""), \
         mock.patch("os.scandir", side_effect=_estale_child_scandir), \
         mock.patch.dict(shared.opts.data, {"extra_ckpt_dirs": estale_extra, "dit_checkpoints": False}):
        sd_models.list_models()
    estale_suppressed_dl = len(dl_calls_estale) == 0

    dl_calls_clean = []
    with mock.patch.object(sd_models, "model_path", empty_local), \
         mock.patch.object(shared.cmd_opts, "no_download_sd_model", False), \
         mock.patch.object(shared.cmd_opts, "ckpt", shared.sd_model_file), \
         mock.patch.object(modelloader, "load_file_from_url", side_effect=lambda *a, **k: dl_calls_clean.append(a) or ""), \
         mock.patch.dict(shared.opts.data, {"extra_ckpt_dirs": "", "dit_checkpoints": False}):
        sd_models.list_models()
    clean_allowed_dl = len(dl_calls_clean) == 1

    # select_checkpoint falls back to healthy local model while preserving opts.sd_model_checkpoint
    with mock.patch.object(sd_models, "model_path", blk_good), \
         mock.patch.dict(shared.opts.data, {"extra_ckpt_dirs": blk_nas, "dit_checkpoints": False}):
        sd_models.list_models()
        nas_info = next(c for c in sd_models.checkpoints_list.values() if c.name_for_extra == "nas_m")
        # Mark blk_nas unhealthy via direct error scan
        catalog_scan.scan_origins(
            "checkpoint",
            [blk_nas],
            lambda p, hb, g: catalog_scan.OriginScanResult("checkpoint", p, "error", (), g, detail="ESTALE", code="network_error", error_count=1, failed_subpaths=(p,)),
            stall_timeout=0.5,
        )
        shared.opts.data["sd_model_checkpoint"] = nas_info.title
        chosen = sd_models.select_checkpoint()
        fallback_ok = (
            chosen.name_for_extra == "good_m"
            and shared.opts.data["sd_model_checkpoint"] == nas_info.title
        )

    checks["0ms fail-fast, cross-scope block persistence, LRU cache blocking, ESTALE auto-download guard, and fallback"] = (
        direct_blk and symfile_blk and symdir_blk
        and dt_d < 30.0 and dt_f < 30.0 and dt_dir < 30.0
        and not any(os.path.abspath(p).startswith(os.path.abspath(blk_nas)) for p in lstat_hits)
        and persists_after_inval
        and lora_lru_blocked and lora_lru_evicted
        and vae_lru_blocked and cn_lru_blocked and ckpt_read_blocked and forge_read_blocked and role_read_blocked
        and estale_suppressed_dl and clean_allowed_dl and fallback_ok
    )

    # ------------------------------------------------------------------
    # 6. FastAPI sync endpoints (non-blocking event loop), no queue_lock
    #    on refresh endpoints, and cross-scope exact-origin Refresh recovery
    # ------------------------------------------------------------------
    app = FastAPI()
    lora_script.api_networks(None, app)
    cn_api.controlnet_api(None, app)
    route_ep = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    sync_routes_ok = all(
        path in route_ep and not inspect.iscoroutinefunction(route_ep[path])
        for path in ("/sdapi/v1/loras", "/sdapi/v1/refresh-loras", "/controlnet/model_list", "/controlnet/control_types")
    )

    q_lock = threading.Lock()
    api_inst = object.__new__(Api)
    api_inst.queue_lock = q_lock
    with q_lock:
        # While queue_lock is held by an active generation, refreshes must NOT deadlock or block!
        done_flags = []
        with mock.patch.object(shared, "refresh_checkpoints", side_effect=lambda: done_flags.append("ckpt")), \
             mock.patch.object(shared_items, "refresh_vae_list", side_effect=lambda: done_flags.append("vae")):
            t_ref = threading.Thread(target=lambda: (api_inst.refresh_checkpoints(), api_inst.refresh_vae()))
            t_ref.start()
            t_ref.join(2.0)
        no_qlock_block = (not t_ref.is_alive()) and done_flags == ["ckpt", "vae"]

    # Cross-scope exact-origin Refresh recovery (lora + model_index on same origin) without unblocking separate downed origin
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()
    rec_lora_dir = os.path.join(data, "rec_lora")
    other_down_dir = os.path.join(data, "other_down")
    write_st(os.path.join(rec_lora_dir, "recovered.safetensors"))
    write_st(os.path.join(other_down_dir, "still_down.safetensors"))

    # Simulate failure on rec_lora_dir in BOTH lora and model_index, plus failure on other_down_dir
    catalog_scan.scan_origins(
        "lora",
        [rec_lora_dir],
        lambda p, hb, g: catalog_scan.OriginScanResult("lora", p, "timeout", (), g, detail="hung", code="timeout", error_count=1, failed_subpaths=(p,)),
    )
    catalog_scan.scan_origins(
        "model_index",
        [rec_lora_dir],
        lambda p, hb, g: catalog_scan.OriginScanResult("model_index", p, "error", (), g, detail="ESTALE", code="network_error", error_count=1, failed_subpaths=(p,)),
    )
    catalog_scan.scan_origins(
        "checkpoint",
        [other_down_dir],
        lambda p, hb, g: catalog_scan.OriginScanResult("checkpoint", p, "error", (), g, detail="ESTALE", code="network_error", error_count=1, failed_subpaths=(p,)),
    )
    blocked_before = catalog_scan.find_blocked_origin_for_path(os.path.join(rec_lora_dir, "recovered.safetensors")) is not None

    with mock.patch.object(shared.cmd_opts, "lora_dir", os.path.join(data, "empty_local_lora")), \
         mock.patch.dict(shared.opts.data, {"extra_lora_dirs": rec_lora_dir, "extra_ckpt_dirs": ""}):
        os.makedirs(os.path.join(data, "empty_local_lora"), exist_ok=True)
        shared_items.refresh_extra_lora_dirs()
        unblocked_after = catalog_scan.find_blocked_origin_for_path(os.path.join(rec_lora_dir, "recovered.safetensors")) is None
        problem_cleared = catalog_scan.get_origin_problem(rec_lora_dir) is None
        listed_after = "recovered" in lora_networks.available_networks
        # Separate downed origin MUST stay blocked!
        other_still_blocked = catalog_scan.find_blocked_origin_for_path(os.path.join(other_down_dir, "still_down.safetensors")) is not None

    checks["sync FastAPI endpoints, lock-free refreshes, and clean exact-origin Refresh recovery"] = (
        sync_routes_ok
        and no_qlock_block
        and blocked_before
        and unblocked_after
        and problem_cleared
        and listed_after
        and other_still_blocked
    )

    # ------------------------------------------------------------------
    # 7. Retired object hash completion never re-injects into live catalogs,
    #    and per-scope publish locks never stall unrelated catalog publishes
    # ------------------------------------------------------------------
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()

    old_dir = os.path.join(data, "retire_old")
    live_dir = os.path.join(data, "retire_live")
    write_st(os.path.join(old_dir, "old.safetensors"))
    write_st(os.path.join(live_dir, "live.safetensors"))

    from modules import hashes as mod_hashes

    # 7a. CheckpointInfo.calculate_shorthash on retired object computes private hash without re-injecting into checkpoints_list/aliases
    with mock.patch.object(sd_models, "model_path", old_dir), \
         mock.patch.dict(shared.opts.data, {"extra_ckpt_dirs": "", "dit_checkpoints": False}):
        sd_models.list_models()
        old_ckpt = next(c for c in sd_models.checkpoints_list.values() if c.name_for_extra == "old")

    h_enter = threading.Event()
    h_release = threading.Event()

    def _paused_sha256(fn, title, use_addnet_hash=False):
        h_enter.set()
        h_release.wait(4)
        return "a1b2c3d4e5f60718293a4b5c6d7e8f90"

    with mock.patch.object(mod_hashes, "sha256", side_effect=_paused_sha256):
        t_hash = threading.Thread(target=old_ckpt.calculate_shorthash)
        t_hash.start()
        assert h_enter.wait(2)
        with mock.patch.object(sd_models, "model_path", live_dir), \
             mock.patch.dict(shared.opts.data, {"extra_ckpt_dirs": "", "dit_checkpoints": False}):
            sd_models.list_models()
        h_release.set()
        t_hash.join(2)

    ckpt_not_reinjected = (
        old_ckpt.shorthash == "a1b2c3d4e5"
        and sorted(c.name_for_extra for c in sd_models.checkpoints_list.values()) == ["live"]
        and "a1b2c3d4e5" not in sd_models.checkpoint_aliases
        and all(c.name_for_extra == "live" for c in sd_models.checkpoint_aliases.values())
    )

    # 7b. NetworkOnDisk.set_hash on retired LoRA updates self.shorthash without re-injecting into available_network_hash_lookup
    with mock.patch.object(shared.cmd_opts, "lora_dir", old_dir), \
         mock.patch.dict(shared.opts.data, {"extra_lora_dirs": ""}):
        lora_networks.list_available_networks()
        old_lora = lora_networks.available_networks["old"]
    with mock.patch.object(shared.cmd_opts, "lora_dir", live_dir), \
         mock.patch.dict(shared.opts.data, {"extra_lora_dirs": ""}):
        lora_networks.list_available_networks()
    old_lora.set_hash("f0e1d2c3b4a5968778695a4b3c2d1e0f")
    lora_not_reinjected = (
        old_lora.shorthash == "f0e1d2c3b4a5"
        and list(lora_networks.available_networks.keys()) == ["live"]
        and "f0e1d2c3b4a5" not in lora_networks.available_network_hash_lookup
        and "f0e1d2c3b4a5" not in lora_facade.available_lora_hash_lookup
    )

    # 7c. Slow publish on scope A (e.g. model_index os.replace) must NOT block publish on scope B (e.g. vae)
    pub_entered = threading.Event()
    pub_release = threading.Event()
    seq_a = catalog_scan.begin_catalog_build("scope_slow_io")

    def _slow_publish():
        pub_entered.set()
        pub_release.wait(4)

    t_pub_a = threading.Thread(target=lambda: catalog_scan.publish_catalog_if_latest("scope_slow_io", seq_a, _slow_publish))
    t_pub_a.start()
    assert pub_entered.wait(2)
    try:
        t_b0 = time.monotonic()
        seq_b = catalog_scan.begin_catalog_build("scope_fast_vae")
        b_done = []
        pub_b_ok = catalog_scan.publish_catalog_if_latest("scope_fast_vae", seq_b, lambda: b_done.append("vae_ok"))
        dt_pub_b_ms = (time.monotonic() - t_b0) * 1000.0
    finally:
        pub_release.set()
        t_pub_a.join(2)

    per_scope_lock_ok = pub_b_ok and b_done == ["vae_ok"] and dt_pub_b_ms < 50.0

    checks["retired hash completion never re-injects and per-scope publish locks isolate cross-family publishes"] = (
        ckpt_not_reinjected and lora_not_reinjected and per_scope_lock_ok
    )

    # ------------------------------------------------------------------
    # 8. Config-change Refresh coalescing onto an in-flight shared origin
    #    performs a clean deferred follow-up so newly added files appear
    #    immediately (without breaking dedup for identical requests or
    #    relaunching stalled workers)
    # ------------------------------------------------------------------
    catalog_scan.reset_all_state()
    model_dirs.invalidate_probe_cache()

    ov_slow = os.path.join(data, "ov_slow")
    ov_fast = os.path.join(data, "ov_fast")
    ov_empty_base = os.path.join(data, "ov_empty_base")
    os.makedirs(ov_empty_base, exist_ok=True)
    write_st(os.path.join(ov_slow, "child", "nas.safetensors"))
    ov_fast_local = os.path.join(ov_fast, "local.safetensors")
    write_st(ov_fast_local)

    with mock.patch.object(shared.cmd_opts, "lora_dir", ov_empty_base), \
         mock.patch.dict(shared.opts.data, {"extra_lora_dirs": f"{ov_slow}\n{ov_fast}"}):
        shared_items.refresh_extra_lora_dirs()
        ov_init = sorted(lora_networks.available_networks.keys())

        ov_slow_enter = threading.Event()
        ov_slow_go = threading.Event()
        ov_local_snap = threading.Event()
        ov_local_go = threading.Event()
        orig_ctor = lora_network.NetworkOnDisk.__init__

        def _ov_scandir(p=".", *a, **kw):
            if os.path.abspath(str(p)) == os.path.abspath(os.path.join(ov_slow, "child")):
                ov_slow_enter.set()
                ov_slow_go.wait(4)
            return orig_scandir(p, *a, **kw)

        def _ov_ctor(obj, name, filename, *a, **kw):
            ret = orig_ctor(obj, name, filename, *a, **kw)
            if os.path.abspath(str(filename)) == os.path.abspath(ov_fast_local) and not ov_local_snap.is_set():
                ov_local_snap.set()
                ov_local_go.wait(3)
            return ret

        try:
            with mock.patch("os.scandir", side_effect=_ov_scandir), \
                 mock.patch.object(lora_network.NetworkOnDisk, "__init__", _ov_ctor):
                t_r1 = threading.Thread(target=shared_items.refresh_extra_lora_dirs)
                t_r1.start()
                assert ov_slow_enter.wait(2)
                assert ov_local_snap.wait(2)
                # While shared ov_fast is mid-metadata after scandir, create latest.safetensors and drop ov_slow
                write_st(os.path.join(ov_fast, "latest.safetensors"))
                shared.opts.data["extra_lora_dirs"] = ov_fast
                t_r2 = threading.Thread(target=shared_items.refresh_extra_lora_dirs)
                t_r2.start()
                time.sleep(0.05)
                ov_local_go.set()
                t_r2.join(3)
                ov_after_r2 = sorted(lora_networks.available_networks.keys())
                ov_slow_go.set()
                t_r1.join(3)
                ov_after_r1 = sorted(lora_networks.available_networks.keys())
        finally:
            ov_local_go.set()
            ov_slow_go.set()

    checks["config-change refresh deferred follow-up sees new files on shared in-flight origin"] = (
        ov_init == ["local", "nas"]
        and ov_after_r2 == ["latest", "local"]
        and ov_after_r1 == ["latest", "local"]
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


def test_catalog_concurrency_and_isolation():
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
