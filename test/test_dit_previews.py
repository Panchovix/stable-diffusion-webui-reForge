import importlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEM = 'sample-dit'


def write_safetensors(path):
    data = json.dumps({'x': {'dtype': 'F16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(data)) + data + bytes(2))


def build(data, extra):
    models = os.path.join(data, 'models')
    sample = os.path.join(models, 'diffusion_models', 'Sample')
    for folder in (sample, os.path.join(extra, 'diffusion', 'Nested'), os.path.join(extra, 'diffusion_models', 'Comfy'), os.path.join(models, 'Stable-diffusion'), os.path.join(models, 'text_encoders'), os.path.join(models, 'VAE'), os.path.join(extra, 'encoders')):
        os.makedirs(folder, exist_ok=True)
    write_safetensors(os.path.join(sample, STEM + '.safetensors'))
    write_safetensors(os.path.join(extra, 'diffusion', 'Nested', 'other.safetensors'))
    write_safetensors(os.path.join(extra, 'diffusion_models', 'Comfy', 'comfy.safetensors'))
    write_safetensors(os.path.join(models, 'text_encoders', 'te.safetensors'))
    write_safetensors(os.path.join(extra, 'encoders', 'te2.safetensors'))
    preview = os.path.join(sample, STEM + '.preview.webp')
    with open(preview, 'wb') as f:
        f.write(b'RIFF\x1a\x00\x00\x00WEBPVP8L\x0d\x00\x00\x00\x2f\x00\x00\x00\x10\x07\x10\x11\x11\x88\x88\xfe\x07\x00')
    return models, preview


def fetched(fn, *args):
    try:
        return type(fn(*args)).__name__
    except Exception as e:
        return type(e).__name__


def run_checks(models, preview, extra):
    from modules import sd_models, shared, ui_extra_networks
    from modules.ui_extra_networks_checkpoints import ExtraNetworksPageCheckpoints

    real = lambda paths: {os.path.realpath(p) for p in paths}
    page = ExtraNetworksPageCheckpoints()
    original = real([v for v in [shared.cmd_opts.ckpt_dir, sd_models.model_path] if v is not None])
    diffusion = real([os.path.join(models, 'diffusion_models'), os.path.join(extra, 'diffusion'), os.path.join(extra, 'diffusion_models')])
    excluded = real([os.path.join(models, 'text_encoders'), os.path.join(models, 'VAE'), os.path.join(extra, 'encoders')])
    checks = {}

    shared.opts.set('dit_checkpoints', True)
    ui_extra_networks.register_page(page)
    on = page.allowed_directories_for_previews()
    buttons = page.create_dirs_view_html('txt2img')
    print('on:', on)
    checks['on: the two original directories plus the diffusion roots'] = real(on) == original | diffusion and len(on) == len(real(on))
    checks['on: text encoder and VAE roots stay out'] = not (real(on) & excluded)
    checks['on: folder buttons for Sample and Nested'] = all(re.search(rf'>\s*{re.escape(os.sep)}?{name}{re.escape(os.sep)}?\s*</button>', buttons) for name in ('Sample', 'Nested'))
    checks['on: fetch_file serves the preview of a diffusion model'] = fetched(ui_extra_networks.fetch_file, preview) == 'FileResponse'
    tree_files = [os.path.join(models, 'diffusion_models', 'Sample', STEM + '.safetensors'), os.path.join(extra, 'diffusion_models', 'Comfy', 'comfy.safetensors')]
    tree = ui_extra_networks.get_tree([os.path.abspath(x) for x in on], {f: ui_extra_networks.ExtraNetworksItem({'filename': f}) for f in tree_files})
    print('tree diffusion_models:', list(tree.get('diffusion_models', {})))
    checks['on: tree view merges roots that share a folder name'] = {os.path.join('diffusion_models', 'Sample'), os.path.join('diffusion_models', 'Comfy')} <= set(tree.get('diffusion_models', {}))

    shared.opts.set('dit_checkpoints', False)
    off = page.allowed_directories_for_previews()
    print('off:', off)
    checks['off: only the two original directories'] = real(off) == original and len(off) == len(original)
    checks['off: no Sample folder button'] = 'Sample' not in page.create_dirs_view_html('txt2img')
    checks['off: the onchange refreshes the allowlist and fetch_file refuses the preview'] = fetched(ui_extra_networks.fetch_file, preview) == 'HTTPException'

    shared.opts.set('dit_checkpoints', True)
    checks['on again: the onchange lets fetch_file serve the preview'] = fetched(ui_extra_networks.fetch_file, preview) == 'FileResponse'

    late = os.path.join(models, 'unet', 'Late')
    os.makedirs(late)
    write_safetensors(os.path.join(late, 'late.safetensors'))
    late_preview = os.path.join(late, 'late.preview.webp')
    with open(preview, 'rb') as src, open(late_preview, 'wb') as dst:
        dst.write(src.read())
    checks['late root: refused before the page refresh'] = fetched(ui_extra_networks.fetch_file, late_preview) == 'HTTPException'
    page.refresh()
    checks['late root: the page refresh lets fetch_file serve the preview'] = fetched(ui_extra_networks.fetch_file, late_preview) == 'FileResponse'
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        extra = os.path.join(data, 'extra')
        models, preview = build(data, extra)
        sys.argv = [os.path.join(ROOT, 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data, '--no-download-sd-model',
                    '--diffusion-models-dir', os.path.join(extra, 'diffusion'), os.path.join(extra, 'diffusion_models'), '--text-encoders-dir', os.path.join(extra, 'encoders')]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module('modules.processing')
        checks = run_checks(models, preview, extra)
    for name, ok in checks.items():
        print('ok  ' if ok else 'FAIL', name)
    print('OK' if all(checks.values()) else 'FAIL')
    return 0 if all(checks.values()) else 1


def test_dit_previews():
    result = subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ['OK'], result.stdout + result.stderr


if __name__ == '__main__':
    sys.exit(main())
