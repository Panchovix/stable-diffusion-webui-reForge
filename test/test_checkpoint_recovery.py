"""Late checkpoint I/O must trigger a fresh, bounded scan without reviving retired roots."""
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def wait_until(condition, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(.01)
    raise AssertionError("checkpoint recovery did not settle")


def run(data):
    import torch
    from safetensors.torch import save_file
    from modules import catalog_scan as scans, sd_models as sd, shared, shared_items
    from modules_forge import model_index

    def checkpoint(folder, name):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (name + '.safetensors')
        save_file({'test.weight': torch.ones(2)}, str(path))
        return path

    def names():
        return {c.name_for_extra for c in sd.checkpoints_list.values()}

    def settled():
        return not scans.recovery_pending('checkpoint')

    real_scan = os.scandir
    slow, good, second = (data / name for name in ('slow', 'good', 'second'))
    old = checkpoint(slow, 'old')
    local = checkpoint(good, 'local')
    checkpoint(second, 'other')
    with mock.patch.object(scans, '_STALL_TIMEOUT_OVERRIDE', .12), \
            mock.patch.object(sd, 'model_path', str(slow)), \
            mock.patch.object(sd, '_EMPTY_CATALOG_GRACE', .6), \
            mock.patch.dict(shared.opts.data, {'sd_model_checkpoint': 'new.safetensors', 'dit_checkpoints': False}):
        release = threading.Event()
        calls = []
        real_info = sd.CheckpointInfo

        def slow_metadata(filename, *args, **kwargs):
            info = real_info(filename, *args, **kwargs)
            calls.append(Path(filename).stem)
            if len(calls) == 1:
                release.wait(5)
            return info

        with mock.patch.object(sd, 'CheckpointInfo', side_effect=slow_metadata):
            sd.list_models()
            assert not names() and not settled()
            assert scans.find_blocked_origin_for_path(str(old))
            for _ in range(3):
                shared_items.refresh_checkpoints()
            assert calls == ['old'], calls
            old.rename(slow / 'new.safetensors')
            timer = threading.Timer(.05, release.set)
            timer.start()
            try:
                assert sd.select_checkpoint().name_for_extra == 'new'
            finally:
                timer.join()
            wait_until(settled)
            assert calls == ['old', 'new'], calls
            assert names() == {'new'} and 'old' not in sd.checkpoint_aliases
            assert not scans.find_blocked_origin_for_path(str(old))
        print('PASS first Generate waits for a fresh catalog, late data discarded, repeated Refresh coalesced')

        gates = {str(slow): threading.Event(), str(second): threading.Event()}

        def block(path='.'):
            gate = gates.get(str(path))
            if gate is not None:
                gate.wait(6)
            return real_scan(path)

        with mock.patch.object(sd, 'model_path', str(good)), \
                mock.patch.object(shared.cmd_opts, 'ckpt', str(local)), \
                mock.patch.dict(shared.opts.data, {'extra_ckpt_dirs': f'{slow}\n{second}'}), \
                mock.patch.object(os, 'scandir', side_effect=block):
            try:
                sd.list_models()
                assert names() == {'local'} and not settled()
                assert sd.select_checkpoint().name_for_extra == 'local'
                shared.opts.data['sd_model_checkpoint'] = 'new.safetensors'
                gates[str(slow)].set()
                wait_until(lambda: names() == {'local', 'new'})
                assert shared.opts.sd_model_checkpoint == 'new.safetensors'
                assert sd.select_checkpoint().name_for_extra == 'new'
                assert scans.find_blocked_origin_for_path(str(second / 'other.safetensors'))
                gates[str(second)].set()
                wait_until(settled)
                assert names() == {'new', 'other', 'local'}
            finally:
                for event in gates.values():
                    event.set()
        print('PASS independent recovery of two disks while the local checkpoint stays usable')

        gates = {str(slow): threading.Event()}
        with mock.patch.object(sd, 'model_path', str(good)), \
                mock.patch.dict(shared.opts.data, {'extra_ckpt_dirs': str(slow)}), \
                mock.patch.object(os, 'scandir', side_effect=block):
            sd.list_models()
            assert not settled()
            shared.opts.data['extra_ckpt_dirs'] = str(second)
            shared_items.refresh_checkpoints()
            assert settled() and names() == {'other', 'local'}
            gates[str(slow)].set()
            wait_until(lambda: scans.pool_stats()['in_flight_scans'] == 0)
            assert names() == {'other', 'local'} and settled()
        print('PASS removed origin cannot reappear after a newer explicit Refresh')

        gates = {str(slow): threading.Event()}
        with mock.patch.object(os, 'scandir', side_effect=block), \
                mock.patch.object(sd, '_EMPTY_CATALOG_GRACE', .09):
            try:
                sd.list_models()
                begin = time.monotonic()
                for _ in range(3):
                    try:
                        sd.select_checkpoint()
                    except FileNotFoundError as exc:
                        assert 'automatically' in str(exc)
                    else:
                        raise AssertionError('blocked checkpoint selected')
                assert time.monotonic() - begin < .24
            finally:
                gates[str(slow)].set()
            wait_until(settled)
            assert names() == {'new'}
        print('PASS empty list waits only once for an unresponsive volume')

        dit = data / 'models' / 'diffusion_models'
        ckpt = checkpoint(dit, 'native')
        real_read = model_index.scan_for_catalog
        for stall_kind in ('index', 'checkpoint'):
            gate = threading.Event()

            def read(path):
                if str(path) == str(ckpt):
                    if stall_kind == 'index':
                        gate.wait(6)
                    return dict(role='diffusion_model', cls='MOSSImage', format='safetensors')
                return real_read(path)

            def build(path, *args, **kwargs):
                if str(path) == str(ckpt) and stall_kind == 'checkpoint':
                    gate.wait(6)
                return real_info(path, *args, **kwargs)

            with mock.patch.dict(shared.opts.data, {'dit_checkpoints': True}), \
                    mock.patch.object(model_index, 'scan_for_catalog', side_effect=read), \
                    mock.patch.object(sd, 'CheckpointInfo', side_effect=build):
                try:
                    sd.list_models()
                    assert names() == {'new'} and not settled(), (stall_kind, names())
                finally:
                    gate.set()
                wait_until(settled)
                assert names() == {'new', 'native'}, (stall_kind, names())
                assert any(getattr(c, 'family', None) and c.family.name == 'MOSSImage' for c in sd.checkpoints_list.values())
            print('PASS native DiT recovery during', stall_kind)


def test_checkpoint_recovery():
    subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, check=True)


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data, '--no-download-sd-model']
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run(Path(data))
    print('OK')
