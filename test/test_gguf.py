import contextlib
import glob
import importlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = []


def find(name):
    for folder in FOLDERS:
        found = sorted(glob.glob(os.path.join(folder, name)) + glob.glob(os.path.join(folder, '*', name)))
        if found:
            return found[0]
    return None


def write_safetensors(path, shapes):
    header, offset = {}, 0
    for name, shape in shapes.items():
        size = 2
        for dim in shape:
            size *= dim
        header[name] = {'dtype': 'F16', 'shape': shape, 'data_offsets': [offset, offset + size]}
        offset += size
    data = json.dumps(header).encode()
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(data)) + data + bytes(offset))


def printed(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args)
    text = out.getvalue()
    sys.stdout.write(text)
    return result, text


def raised(fn, *args):
    try:
        fn(*args)
    except Exception as e:
        return f'{type(e).__name__}: {e}'
    return None


def by_name(name):
    import comfy.supported_models
    from modules_forge import families
    return families.describe(next(cls for cls in comfy.supported_models.models if cls.__name__ == name))


def cu2_checks(scratch):
    import torch
    import comfy.model_base
    import comfy.model_management
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    import role_oracle
    from modules_forge import forge_loader, role_loader

    checks = {}
    toy = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Linear(1, 1), torch.nn.Linear(1, 1))
    toy[0].quant_format, toy[0]._full_precision_mm = 'int8_tensorwise', True
    toy[1].quant_format, toy[1]._full_precision_mm = 'w6a8_int8', False
    toy[2]._full_precision_mm = True
    checks['CU2: the detector lists the quantized layers that dequantize, not the ones with a kernel nor the plain ones'] = role_loader.dequantized_formats(toy) == ['int8_tensorwise']

    nf4 = os.path.join(scratch, 'encoder-nf4.safetensors')
    write_safetensors(nf4, {'model.layers.0.mlp.weight': [4, 4], 'model.layers.0.mlp.weight.quant_state.bitsandbytes__nf4': [4]})
    anima = by_name('Anima')
    errors = [raised(role_loader.load_text_encoders, [nf4], anima), raised(role_loader.load_vae, nf4)]
    print('reject by role:', errors)
    checks['CA5 by role: an NF4 file as text encoder or VAE is rejected with its name and format before loading'] = all(e and e.startswith('RuntimeError: encoder-nf4.safetensors: bitsandbytes NF4') for e in errors)

    meta = {'initial_device': torch.device('meta')}
    cases = {'MiniMaxH3': 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors', 'Krea2': 'qwen3vl_4b_fp8_scaled.safetensors', 'Anima': 'qwen_3_06b_base.safetensors'}
    notices = {}
    for family, name in cases.items():
        path = find(name)
        if path is None:
            print('skip: not found', name)
            continue
        with role_oracle.meta_mode():
            _, text = printed(role_loader.load_text_encoders, [path], by_name(family), meta)
        notices[family] = [line for line in text.splitlines() if 'dequantizes them to encode' in line]
    print('text encoder notices:', notices)
    if len(notices) == len(cases):
        checks['CU2: one notice per load for the int8 TE of H3 and the fp8 TE of Krea2, none for the bf16 TE of Anima'] = (
            notices['MiniMaxH3'] == ['Notice: the text encoder qwen3vl_32b_minimax_h3_int8_convrot.safetensors stores int8_tensorwise weights and dequantizes them to encode']
            and notices['Krea2'] == ['Notice: the text encoder qwen3vl_4b_fp8_scaled.safetensors stores float8_e4m3fn weights and dequantizes them to encode']
            and notices['Anima'] == [])

    path = find('minimax_h3_fl2va_pruned_w6a8.safetensors')
    if path is None:
        print('skip: not found minimax_h3_fl2va_pruned_w6a8.safetensors')
    else:
        sd, metadata = role_oracle.meta_state_dict(path)
        options = role_loader.model_options(sd, metadata, 'Automatic', comfy.model_management.get_torch_device())
        with role_oracle.meta_mode(comfy.model_base.BaseModel):
            patcher, text = printed(role_loader.load_diffusion_model, sd, metadata, path, options)
        modes = forge_loader.quant_modes(patcher.model.diffusion_model, patcher.load_device)
        print('w6a8 DiT formats:', modes)
        checks['CU2: the w6a8 DiT of H3 lists int8_tensorwise and w6a8_int8 and gives no text encoder notice'] = sorted(modes) == ['int8_tensorwise', 'w6a8_int8'] and 'dequantizes them to encode' not in text
    return checks


def run_checks(scratch):
    checks = {}
    with __import__('torch').inference_mode():
        checks.update(cu2_checks(os.path.join(scratch, 'cu2')))
    return checks


def main():
    args = sys.argv[1:]
    FOLDERS.extend(os.path.abspath(x) for x in args)
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module('modules.processing')
        for name in ('cu2',):
            os.makedirs(os.path.join(data, 'scratch', name))
        checks = run_checks(os.path.join(data, 'scratch'))
    for name, ok in checks.items():
        print('ok  ' if ok else 'FAIL', name)
    print('OK' if all(checks.values()) else 'FAIL')
    return 0 if all(checks.values()) else 1


def test_gguf():
    result = subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ['OK'], result.stdout + result.stderr


if __name__ == '__main__':
    sys.exit(main())
