"""Gallery saves and ZIP filenames must be independent of the currently loaded model."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def check_names():
    from modules import images, sd_models
    previous = SimpleNamespace(sd_model_name='My Model', sd_model_hash='abcd', batch_size=1)
    other = SimpleNamespace(sd_checkpoint_info=SimpleNamespace(name_for_extra='Other'), sd_model_hash='xyz')

    def name(p, pattern='[model_name]_[model_hash]'):
        return images.FilenameGenerator(p, 42, 'teapot', None, zip=True).apply(pattern)

    with patch.object(sd_models.model_data, 'get_sd_model', side_effect=AssertionError('Unexpected model access')):
        with patch.object(sd_models.model_data, 'sd_model', None):
            assert name(previous) == 'My Model_abcd'
            assert name(previous, '[[model_name]]_[seed]-[seed_last]') == '[My Model]_42'
            assert name(None) == 'unknown_unknown'
        with patch.object(sd_models.model_data, 'sd_model', other):
            assert name(previous) == 'My Model_abcd'
            assert name(None) == 'Other_xyz'
            assert name(SimpleNamespace(sd_model_name='Old')) == 'Old_unknown'
            assert '/' not in name(SimpleNamespace(sd_model_name='dir/model', sd_model_hash='../hash'))


def test_saved_gallery_names():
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
        check_names()
    print('OK')
