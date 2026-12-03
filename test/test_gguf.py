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
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = []
KLEIN = 'flux-2-klein-4b-Q4_K_M.gguf'
SYNTHETIC = ('F32', 'F16', 'BF16', 'Q8_0', 'Q5_1', 'Q5_0', 'Q4_1', 'Q4_0')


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


def rchar():
    with open('/proc/self/io', 'rb', buffering=0) as f:
        data = f.read()
    return int(data.split(b'rchar:')[1].split()[0]), len(data)


def measured(fn, *args):
    before, length = rchar()
    out = fn(*args)
    after, _ = rchar()
    return out, after - before - length


def cosine(a, b):
    import torch
    a, b = a.double().flatten(), b.double().flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item(), ((a - b).norm() / b.norm()).item(), (a - b).abs().max().item()


def write_gguf(path, arch, tensors, kv=None):
    import gguf
    import numpy as np
    writer = gguf.GGUFWriter(path, arch)
    for key, value in (kv or {}).items():
        writer.add_array(key, value) if isinstance(value, list) else writer.add_uint32(key, value)
    for name, (kind, array) in tensors.items():
        qtype = gguf.GGMLQuantizationType[kind]
        if kind in ('F32', 'F16'):
            writer.add_tensor(name, array.astype(np.float32 if kind == 'F32' else np.float16))
        else:
            writer.add_tensor(name, gguf.quants.quantize(array, qtype), raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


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


def reader_checks(scratch):
    import gguf
    import numpy as np
    import torch
    from modules_forge.gguf import dequant, ops, reader

    checks = {}
    rng = np.random.default_rng(0)
    arrays = {f'model.diffusion_model.w.{kind}': (kind, rng.standard_normal((48, 256)).astype(np.float32)) for kind in SYNTHETIC}
    arrays['model.diffusion_model.v.Q8_0'] = ('Q8_0', rng.standard_normal((2, 3, 64)).astype(np.float32))
    arrays['other.weight'] = ('F32', rng.standard_normal(8).astype(np.float32))
    path = os.path.join(scratch, 'synthetic.gguf')
    write_gguf(path, 'flux', arrays, {'general.file_type': 7, 'comfy.gguf.orig_shape.model.diffusion_model.v.Q8_0': [6, 64]})
    (info, used) = measured(reader.header, path)
    sd, metadata = reader.load(path)
    shapes = {name: list(t['shape']) for name, t in info['tensors'].items()}
    print('synthetic header:', info['arch'], info['data_offset'], 'bytes read', used, shapes)
    checks['header: GGUF shapes in torch order, comfy.gguf.orig_shape kept, data offset of GGUFReader, nothing read past the metadata'] = (
        shapes['model.diffusion_model.w.Q4_0'] == [48, 256] and shapes['model.diffusion_model.v.Q8_0'] == [6, 64]
        and info['data_offset'] == gguf.GGUFReader(path).data_offset and used <= info['data_offset'] and reader.types(info)['Q8_0'] == 2)
    checks['load: the model.diffusion_model. prefix stripped, GGMLTensor with tensor_type and the original shape, file type in the label'] = (
        sorted(sd) == sorted(name.removeprefix('model.diffusion_model.') for name in arrays if name.startswith('model.'))
        and all(isinstance(v, ops.GGMLTensor) and list(v.shape) == shapes['model.diffusion_model.' + k] for k, v in sd.items())
        and reader.label(metadata, [v.tensor_type for v in sd.values()]) == 'Q8_0' and reader.label({}, [v.tensor_type for v in sd.values()]) == 'Q8_0')

    worst, raw = {}, {t.name: t for t in gguf.GGUFReader(path).tensors}
    for kind in SYNTHETIC:
        tensor = sd[f'w.{kind}']
        exact = dequant.dequantize_tensor(tensor, torch.float32, torch.float32)
        ref = torch.from_numpy(gguf.quants.dequantize(raw[f'model.diffusion_model.w.{kind}'].data, tensor.tensor_type).astype(np.float32)).reshape(exact.shape)
        default = dequant.dequantize_tensor(tensor, torch.float32)
        worst[kind] = (torch.equal(exact, ref), (default - ref).abs().max().item() / ref.abs().max().item())
    print('synthetic dequant (float32 path equal to gguf.quants, default path max error over max |w|):', worst)
    checks['dequant: torch in float32 equals gguf.quants.dequantize for F32, F16, BF16, Q8_0, Q5_1, Q5_0, Q4_1 and Q4_0'] = all(equal for equal, _ in worst.values())

    linear = ops.GGMLOps.Linear(256, 48, bias=False)
    linear.load_state_dict({'weight': sd['w.Q4_0']})
    x = torch.randn(3, 256, generator=torch.Generator().manual_seed(0))
    checks['GGMLOps.Linear: forward equals F.linear with the dequantized weight, comfy_force_forward set'] = torch.equal(linear(x), torch.nn.functional.linear(x, dequant.dequantize_tensor(sd['w.Q4_0'], torch.float32))) and linear.comfy_force_forward

    unknown = os.path.join(scratch, 'unknown-arch.gguf')
    write_gguf(unknown, 'imaginary', {'w': ('F32', rng.standard_normal(8).astype(np.float32))})
    from modules_forge import role_loader
    errors = [raised(role_loader.reject, unknown), raised(role_loader.reject, path), raised(role_loader.load_vae, path)]
    print('GGUF rejections:', errors)
    checks['rejection: an unknown architecture, tensors of no pinned model and a GGUF VAE give a legible error with the file and the format'] = errors == [
        "RuntimeError: unknown-arch.gguf: GGUF architecture 'imaginary' with tensors that match no diffusion model of the pinned ComfyUI",
        "RuntimeError: synthetic.gguf: GGUF architecture 'flux' with tensors that match no diffusion model of the pinned ComfyUI",
        'RuntimeError: synthetic.gguf: GGUF VAEs are not supported, use a safetensors VAE']

    saved = sys.modules.get('gguf')
    sys.modules['gguf'] = None
    try:
        headless = reader.detect(reader.header(path))['role'], raised(reader.load, path)
    finally:
        sys.modules['gguf'] = saved
    print('without the gguf package:', headless)
    checks['without the gguf package the header and the detection work and loading names the file and the package'] = headless == ('unknown', 'RuntimeError: synthetic.gguf: loading a GGUF file needs the gguf package, install it with pip install gguf==0.19.0')
    return checks


def klein_checks(full):
    import gguf
    import numpy as np
    import torch
    from unittest import mock
    import comfy.memory_management
    import comfy.model_management
    import comfy.model_patcher
    import comfy.utils
    from modules import sd_models
    from modules.timer import Timer
    from modules_forge import forge_loader, role_loader
    from modules_forge.gguf import dequant, ops, patcher as gguf_patcher, reader
    from modules_forge.unet_patcher import UnetPatcher

    checks = {}
    path = find(KLEIN)
    if path is None:
        print('skip: not found', KLEIN)
        return checks
    info, used = measured(reader.header, path)
    bf16 = find('flux-2-klein-4b.safetensors')
    shapes = {name: t['shape'] for name, t in info['tensors'].items()}
    same = None
    if bf16 is not None:
        with open(bf16, 'rb') as f:
            head = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
        same = {k: v['shape'] for k, v in head.items() if k != '__metadata__'} == shapes
    print('Klein header:', info['arch'], len(shapes), reader.types(info), 'kv', info['kv'], 'data offset', info['data_offset'], 'bytes read', used, 'shapes equal to the bf16 header', same)
    checks['Klein Q4_K_M: 149 tensors, F32 60, Q4_K 50, Q5_K 30, BF16 9, arch flux, the shapes of its bf16 file'] = (
        info['arch'] == 'flux' and len(shapes) == 149 and reader.types(info) == {'F32': 60, 'Q4_K': 50, 'Q5_K': 30, 'BF16': 9} and used <= info['data_offset'] and same is not False)
    checks['Klein Q4_K_M: Flux2 diffusion model by model_config_from_unet on the original shapes, accepted by reject'] = reader.detect(info) == {'role': 'diffusion_model', 'cls': 'Flux2', 'prefix': ''} and role_loader.rejection(path) is None

    raw = gguf.GGUFReader(path)
    kinds = {}
    for tensor in raw.tensors:
        kinds.setdefault(tensor.tensor_type.name, []).append(tensor)
    sd, metadata = reader.load(path)
    exact, errors = {}, {}
    for kind, tensors in kinds.items():
        for tensor in tensors[:2] + [max(tensors, key=lambda t: t.n_elements)]:
            weight = sd[tensor.name]
            ref = torch.from_numpy(gguf.quants.dequantize(tensor.data, tensor.tensor_type).astype(np.float32)).reshape(weight.shape)
            exact.setdefault(kind, []).append(torch.equal(dequant.dequantize_tensor(weight, torch.float32, torch.float32), ref))
            errors[kind] = max(errors.get(kind, 0), (dequant.dequantize_tensor(weight, torch.float32) - ref).abs().max().item() / ref.abs().max().item())
    print('Klein dequant, two tensors and the largest per type: float32 path equal', exact, 'default path max error over max |w|', errors)
    checks['Klein dequant: torch in float32 equals gguf.quants.dequantize for F32, BF16, Q4_K and Q5_K, the fp16 scales of the default path stay within 0.2% of max |w|'] = all(all(v) for v in exact.values()) and set(exact) == {'F32', 'BF16', 'Q4_K', 'Q5_K'} and max(errors.values()) < 2e-3

    info_ckpt = sd_models.CheckpointInfo(path)
    with mock.patch.object(info_ckpt, 'calculate_shorthash', lambda: None):
        loaded, loaded_metadata = sd_models.get_checkpoint_state_dict(info_ckpt, Timer())
    checks['sd_models: a .gguf checkpoint is read by the GGUF reader with its kv as metadata'] = len(loaded) == 149 and all(isinstance(v, ops.GGMLTensor) or v.dtype == torch.float32 for v in loaded.values()) and loaded_metadata.get('general.architecture') == 'flux'
    del loaded

    device = comfy.model_management.get_torch_device()
    options, text = printed(role_loader.model_options, sd, metadata, 'bf16', device, None, path)
    checks['sd_unet_dtype does not apply to a GGUF file, with the notice of quantized files'] = 'dtype' not in options and 'does not apply to flux-2-klein-4b-Q4_K_M.gguf' in text

    class Dynamic(comfy.model_patcher.ModelPatcher):
        pass

    gguf_patcher.classic_notice.cache_clear()
    with mock.patch.object(comfy.model_patcher, 'CoreModelPatcher', Dynamic), mock.patch.object(comfy.memory_management, 'aimdo_enabled', True):
        patcher, text = printed(role_loader.load_diffusion_model, sd, metadata, path, options)
        _, again = printed(gguf_patcher.classic_notice)
    gguf_patcher.classic_notice.cache_clear()
    unet = UnetPatcher.from_model_patcher(patcher)
    print('patchers:', type(patcher).__name__, type(unet).__name__, 'notice', text.strip())
    checks['patcher: with dynamic VRAM as the core patcher a GGUF model still loads with the classic one, once noticed, and the forge UnetPatcher keeps the GGUF class'] = (
        type(patcher) is gguf_patcher.GGUFModelPatcher and not patcher.is_dynamic() and isinstance(unet, gguf_patcher.GGUFUnetPatcher) and not unet.is_dynamic()
        and text.count('Notice: GGUF models load with the classic model patcher') == 1 and again == '' and type(unet.clone()) is gguf_patcher.GGUFUnetPatcher)
    weights = forge_loader.role_weights(unet.model.diffusion_model, unet.model.get_dtype(), device)
    print('weights format:', weights)
    checks['Weights format: the GGUF type of the DiT as emulated, after its dtype'] = weights == f"{str(unet.model.get_dtype()).removeprefix('torch.')} gguf Q4_K_M emulated"

    if full:
        generator = torch.Generator().manual_seed(0)
        x, context, timestep = torch.randn(1, 128, 16, 16, generator=generator), torch.randn(1, 16, 7680, generator=generator), torch.tensor([0.7])
        comfy.model_management.load_models_gpu([unet])
        start = time.time()
        out = unet.model.apply_model(x, timestep, c_crossattn=context)
        seconds = time.time() - start
        comfy.model_management.unload_all_models()
        del unet, patcher, sd
        if bf16 is None:
            print('skip: not found flux-2-klein-4b.safetensors')
        else:
            state = comfy.utils.load_torch_file(bf16)
            reference = role_loader.load_diffusion_model(state, {}, bf16, role_loader.model_options(state, {}, 'Automatic', device, None, bf16))
            start = time.time()
            expected = reference.model.apply_model(x, timestep, c_crossattn=context)
            cos, rel, worst = cosine(out, expected)
            print(f'info Klein step, latent [1, 128, 16, 16], t 0.7, float32 on the CPU: GGUF against bf16 cos {cos:.5f} relative error {rel:.4f} max abs {worst:.4f}, {seconds:.1f} s against {time.time() - start:.1f} s')
            checks['Klein step: GGUF against its bf16 file, cos at least 0.99 (measured 0.99294)'] = cos >= 0.99
            del reference, state
    return checks


def run_checks(scratch, full):
    checks = {}
    with __import__('torch').inference_mode():
        checks.update(cu2_checks(os.path.join(scratch, 'cu2')))
        checks.update(reader_checks(os.path.join(scratch, 'reader')))
        checks.update(klein_checks(full))
    return checks


def main():
    args = sys.argv[1:]
    full = '--full' in args
    FOLDERS.extend(os.path.abspath(x) for x in args if x != '--full')
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module('modules.processing')
        startup = 'gguf' not in sys.modules
        for name in ('cu2', 'reader'):
            os.makedirs(os.path.join(data, 'scratch', name))
        checks = {'startup: no module imports the gguf package before a GGUF file is loaded': startup}
        checks.update(run_checks(os.path.join(data, 'scratch'), full))
    for name, ok in checks.items():
        print('ok  ' if ok else 'FAIL', name)
    print('OK' if all(checks.values()) else 'FAIL')
    return 0 if all(checks.values()) else 1


def test_gguf():
    result = subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ['OK'], result.stdout + result.stderr


if __name__ == '__main__':
    sys.exit(main())
