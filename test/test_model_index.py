import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROLES = {'unknown': 'desconocido'}


def rchar():
    with open('/proc/self/io', 'rb', buffering=0) as f:
        data = f.read()
    return int(data.split(b'rchar:')[1].split()[0]), len(data)


def measured(fn, *args):
    before, length = rchar()
    out = fn(*args)
    after, _ = rchar()
    return out, after - before - length


def header_of(path):
    with open(path, 'rb', buffering=0) as f:
        size = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(size))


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


def write_gguf(path):
    def string(text):
        return struct.pack('<Q', len(text)) + text.encode()

    meta = b'GGUF' + struct.pack('<IQQ', 3, 1, 1) + string('general.architecture') + struct.pack('<I', 8) + string('flux') + string('w') + struct.pack('<IQIQ', 1, 4, 0, 0)
    with open(path, 'wb') as f:
        f.write(meta + bytes(-len(meta) % 32) + struct.pack('<4f', 1, 2, 3, 4))
    return len(meta), len(meta) + -len(meta) % 32


def bases(expected):
    found = {}
    for row in expected['archivos']:
        tag, rel = row['origen'].split(':', 1)
        candidates = {path[:-len(rel)] for path in [row['ruta']] + row.get('vistas', []) if path.endswith('/' + rel)}
        found[tag] = found[tag] & candidates if tag in found else candidates
    return {tag: sorted(candidates)[0] for tag, candidates in found.items()}


def synthetic_checks(model_index, scratch):
    from modules import shared

    checks = {}
    a, b = os.path.join(scratch, 'a'), os.path.join(scratch, 'b')
    os.makedirs(a)
    os.symlink(a, b)
    write_safetensors(os.path.join(a, 'decoder.safetensors'), {'decoder.conv_in.weight': [8, 4, 3, 3], 'encoder.conv_in.weight': [8, 3, 3, 3]})
    open(os.path.join(a, 'partial.safetensors.part'), 'wb').close()
    open(os.path.join(a, 'empty.safetensors'), 'wb').close()
    with open(os.path.join(a, 'quantized.gguf'), 'wb') as f:
        f.write(b'GGUF' + struct.pack('<IQQ', 3, 7, 11) + bytes(64))
    metadata, data_offset = write_gguf(os.path.join(a, 'tensor.gguf'))
    with open(os.path.join(a, 'pickled.ckpt'), 'wb') as f:
        f.write(bytes(64))
    found = model_index.files([a, b])
    names = sorted(os.path.basename(path) for path in found)
    print('synthetic files:', names)
    checks['.part and empty files ignored, a folder and its link give each file once'] = names == ['decoder.safetensors', 'pickled.ckpt', 'quantized.gguf', 'tensor.gguf']
    saved, shared.cmd_opts.text_encoders_dir = shared.cmd_opts.text_encoders_dir, [a, b]
    checks['root folders deduplicated by real path'] = [root for root in model_index.roots() if os.path.realpath(root) == os.path.realpath(a)] == [a]
    shared.cmd_opts.text_encoders_dir = saved
    entries = {os.path.basename(path): model_index.scan(path) for path in found}
    print('synthetic entries:', entries)
    tensor, broken = entries['tensor.gguf'], entries['quantized.gguf']
    checks['role by keys, a GGUF tensor of no model unknown and unsupported, a truncated GGUF an error, pickles not opened'] = (
        (entries['decoder.safetensors']['role'], entries['pickled.ckpt']['format']) == ('vae', 'pickle')
        and (tensor['format'], tensor['role'], tensor['header'], tensor['gguf']) == ('gguf', 'unknown', data_offset, {'version': 3, 'tensors': 1, 'kv': 1, 'arch': 'flux', 'types': {'F32': 1}}) and 'unsupported' in tensor
        and (broken['format'], broken['role']) == ('gguf', 'unknown') and broken['error'].startswith('ValueError'))
    _, used = measured(model_index.scan, os.path.join(a, 'pickled.ckpt'))
    checks['a pickle reads 0 bytes, a GGUF its metadata and nothing of its tensors, a truncated GGUF at most the file'] = used == 0 and measured(model_index.scan, os.path.join(a, 'tensor.gguf'))[1] == metadata and measured(model_index.scan, os.path.join(a, 'quantized.gguf'))[1] <= 88
    return checks


# files under the bases of the expected table and the role and class their header gives
ON_DISK = {
    'checkpoints/hidream_o1_image_dev_fp8_scaled.safetensors': ('checkpoint', 'HiDreamO1'),
    'diffusion_models/flux3-image-klein-bf16.safetensors': ('diffusion_model', 'Flux3'),
}


def folder_checks(scratch):
    import types
    from unittest import mock
    import comfy.sd
    import comfy.supported_models
    import torch
    from modules import paths, sd_text_encoder, shared
    from modules_forge import families, role_loader

    checks = {}
    encoders = os.path.join(scratch, 'text_encoders')
    parts = {'one': ['clip_l'], 'pair': ['clip_l', 't5xxl'], 'sd3': ['clip_g', 'clip_l', 't5xxl'], 'hidream': ['clip_g', 'clip_l', 'llama', 't5xxl'], 'five': ['a', 'b', 'c', 'd', 'e']}
    for folder, names in parts.items():
        os.makedirs(os.path.join(encoders, folder))
        for name in names:
            write_safetensors(os.path.join(encoders, folder, name + '.safetensors'), {f'{name}.weight': [2, 2]})
    # a GGUF part counts when it is a text encoder: llama of HiDream-I1 next to three safetensors, not a stray GGUF next to a pair
    os.makedirs(os.path.join(encoders, 'hidream_gguf'))
    for name in ('clip_g.safetensors', 'clip_l.safetensors', 't5xxl.safetensors', 'llama.gguf'):
        open(os.path.join(encoders, 'hidream_gguf', name), 'wb').close()
    open(os.path.join(encoders, 'pair', 'stray.gguf'), 'wb').close()
    with mock.patch.object(paths, 'models_path', scratch), mock.patch.object(shared.cmd_opts, 'text_encoders_dir', None), mock.patch.object(shared.cmd_opts, 'ckpt_dir', None), mock.patch.object(sd_text_encoder, 'gguf_text_encoder', lambda path: os.path.basename(path) == 'llama.gguf'):
        sd_text_encoder.list_text_encoders()
        folders = {option.label: option for option in sd_text_encoder.text_encoder_options if option.te_info.filenames}
    print('text encoder folders listed:', {label: len(option.te_info.filenames) for label, option in folders.items()})
    checks['text encoder folders of 2, 3 and 4 files are one choice each with its label, of 1 and 5 files none, a GGUF text encoder counts as a part and another GGUF does not'] = (
        sorted(folders) == ['TE: hidream (L+G+T5+Llama)', 'TE: hidream_gguf (L+G+T5+Llama)', 'TE: pair (L+G)', 'TE: sd3 (L+G+T5)'] and len(folders['TE: pair (L+G)'].te_info.filenames) == 2)

    calls = []

    def load(state_dicts, **kwargs):
        calls.append((len(state_dicts), kwargs['clip_type']))
        return types.SimpleNamespace(cond_stage_model=torch.nn.Module())

    loaded = {}
    with mock.patch.object(comfy.sd, 'load_text_encoder_state_dicts', load):
        for label, cls in (('TE: sd3 (L+G+T5)', comfy.supported_models.SD3), ('TE: hidream (L+G+T5+Llama)', comfy.supported_models.HiDream)):
            option = folders.get(label)
            if option is not None:
                loaded[label] = option.create_text_encoder(families.describe(cls))._load_clip_from_checkpoint() is not None
    print('state dicts and clip type passed to load_text_encoder_state_dicts:', calls)
    checks['the loader passes every file of a folder of 3 or 4 to load_text_encoder_state_dicts with the clip type of the family'] = calls == [(3, comfy.sd.CLIPType.SD3), (4, comfy.sd.CLIPType.HIDREAM)] and all(loaded.values()) and len(loaded) == 2
    errors = []
    with mock.patch.object(comfy.sd, 'load_text_encoder_state_dicts', load):
        for label, cls in (('TE: sd3 (L+G+T5)', comfy.supported_models.HiDream), ('TE: hidream (L+G+T5+Llama)', comfy.supported_models.SD3)):
            try:
                role_loader.load_text_encoders(folders[label].te_info.filenames, families.describe(cls))
            except RuntimeError as e:
                errors.append(str(e))
    print('mismatched folders:', errors)
    checks['three files for HiDream-I1 and four for SD3 stop before loading, ComfyUI would build the other encoder'] = len(calls) == 2 and errors == [
        'HiDream-I1 cannot load the text encoder clip_g.safetensors, clip_l.safetensors, t5xxl.safetensors: ComfyUI reads 3 files only as the SD3 text encoder',
        'Stable Diffusion 3 cannot load the text encoder clip_g.safetensors, clip_l.safetensors, llama.safetensors, t5xxl.safetensors: ComfyUI reads 4 files only as the HiDream-I1 text encoder']
    sd_text_encoder.list_text_encoders()
    return checks


def checkpoint_checks(model_index, scratch, expected=None):
    checks = {}
    os.makedirs(scratch)
    hidream_o1, flux3 = os.path.join(scratch, 'hidream_o1.safetensors'), os.path.join(scratch, 'flux3.safetensors')
    write_safetensors(hidream_o1, {'model.t_embedder1.mlp.0.weight': [4, 4], 'model.x_embedder.proj1.weight': [4, 4], 'model.language_model.embed_tokens.weight': [4, 4]})
    write_safetensors(flux3, {'content_mode_blocks.image.0.attn_out.weight': [256, 256], 'single_stream_modulations.txt.lin.weight': [4, 256], 'txt_mode_blocks.0.attn_out.weight': [4, 4], 'single_blocks.0.qkv.weight': [4, 4]})
    entries = {name: model_index.scan(path) for name, path in (('HiDreamO1', hidream_o1), ('Flux3', flux3))}
    print('synthetic entries:', entries)
    checks['a HiDream-O1 file with its text encoder and VAE inside is a checkpoint, a Flux3 file a diffusion model'] = (
        [(entry['role'], entry.get('cls')) for entry in entries.values()] == [('checkpoint', 'HiDreamO1'), ('diffusion_model', 'Flux3')])
    for rel, want in ON_DISK.items() if expected else []:
        found = [base + rel for base in sorted(set(bases(expected).values())) if os.path.exists(base + rel)]
        if not found:
            print('skip: not found', rel)
        for path in found:
            entry = model_index.scan(path)
            print(rel, {k: entry.get(k) for k in ('role', 'cls', 'prefix', 'read')})
            checks[f'{os.path.basename(path)} from its header: {want[0]} of {want[1]}'] = (entry['role'], entry.get('cls')) == want
    return checks


def table_checks(model_index, expected, scratch):
    checks = {}
    base = bases(expected)
    folders = {row['origen'].split('/')[0] for row in expected['archivos']} | {'M:Stable-diffusion', 'M:text_encoder'}
    roots = [base[tag] + folder for tag, folder in (name.split(':') for name in sorted(folders))]
    print('roots:', roots)
    te, tes = base['M'] + 'text_encoder', base['M'] + 'text_encoders'
    checks['M:text_encoder and M:text_encoders give the same files once'] = model_index.files([te, tes]).keys() == model_index.files([tes]).keys() and len(model_index.files([te, tes])) > 0

    cache_file = os.path.join(scratch, 'cache', 'model_index.json')
    got = model_index.index(roots, cache_file)
    rows = {row['ruta']: row for row in expected['archivos']}
    diffs = []
    for path in sorted(set(rows) | set(got)):
        row, entry = rows.get(path), got.get(path)
        if row is None or entry is None:
            diffs.append((row['origen'] if row else entry['file'], 'ruta', 'present' if row else None, 'present' if entry else None))
            continue
        branch = entry.get('vae_branch')
        pairs = {
            'rol': (row['rol'], ROLES.get(entry['role'], entry['role'])),
            'clase': (row['clase_comfy'], entry.get('cls')),
            'te_model': (row['te_model'], entry.get('te_model')),
            'rama_vae': ((row['rama_vae'] or {}).get('linea'), branch and f'sd.py:{branch}'),
            'prefijo': (row['prefijo'], entry.get('prefix')),
            'lee_tensor': (row.get('lee_tensor'), (entry.get('read') or [None])[0]),
        }
        diffs += [(row['origen'], field, want, have) for field, (want, have) in pairs.items() if want != have]
    for diff in diffs:
        print('discrepancy', *diff)
    print('rows', len(rows), 'entries', len(got), 'discrepancies', len(diffs))
    checks['every row of the expected table detected the same (path, role, class, TE model, VAE branch, prefix, tensor read)'] = not diffs

    moved = [(row['origen'], row['rol'], ROLES.get(got[path]['role'], got[path]['role'])) for path, row in rows.items() if path in got and row['origen'].split(':', 1)[1].split('/')[0] in ('text_encoder', 'text_encoders') and row['rol'] != 'text_encoder']
    print('in a text encoder folder and not a text encoder (origin, expected, detected):', moved)
    checks['role by detection and not by folder: a VAE in a text encoder folder is a VAE'] = any(want == 'vae' for _, want, _ in moved) and all(want == have for _, want, have in moved)

    over, worst, reads = [], (0, None), []
    for path, entry in sorted(got.items()):
        _, used = measured(model_index.scan, path)
        info = header_of(path) if entry['format'] == 'safetensors' else {}
        extra = sum(info[k]['data_offsets'][1] - info[k]['data_offsets'][0] for k in entry.get('read', []))
        if used > entry.get('header', 0) + extra:
            over.append((entry['file'], used, entry.get('header', 0), extra))
        if extra:
            reads.append((os.path.basename(path), entry['read'], entry['header'], extra, used))
        elif used > worst[0]:
            worst = (used, os.path.basename(path), entry.get('header', 0))
        scaled = sum(k.endswith('.scale_input') for k in info)
        if scaled:
            print('old scaled fp8:', os.path.basename(path), scaled, '.scale_input, bytes read', used, 'header + 8', entry['header'])
    for item in reads:
        print('tensor read by the detection:', item)
    print('largest read without a tensor read: %d bytes, %s, header + 8 = %d' % worst)
    for item in over:
        print('over:', item)
    checks['bytes read per file are at most the header + 8, plus the tensor the detection reads'] = not over and len(reads) > 0

    calls, scan = [], model_index.scan
    model_index.scan = lambda path: calls.append(path) or scan(path)
    mtime = os.stat(cache_file).st_mtime_ns
    again, used = measured(model_index.index, roots, cache_file)
    model_index.scan = scan
    print('second pass: %d headers read, %d bytes read, cache file %d bytes' % (len(calls), used, os.path.getsize(cache_file)))
    checks['cache written and reused: the second pass reads no header and only the cache file'] = not calls and again == got and used <= os.path.getsize(cache_file) + 4096 and os.stat(cache_file).st_mtime_ns == mtime
    return checks


def run_checks(expected_path=None, scratch=None):
    from modules_forge import model_index

    scratch = scratch or tempfile.mkdtemp()
    checks = synthetic_checks(model_index, os.path.join(scratch, 'synthetic'))
    checks.update(folder_checks(os.path.join(scratch, 'folders')))
    expected = None
    if expected_path:
        with open(expected_path, encoding='utf-8') as f:
            expected = json.load(f)
    checks.update(checkpoint_checks(model_index, os.path.join(scratch, 'checkpoints'), expected))
    if expected:
        checks.update(table_checks(model_index, expected, os.path.join(scratch, 'table')))
    else:
        print('no expected table given: the checks over model folders are skipped')
    return checks


def main():
    expected = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('MODEL_INDEX_EXPECTED')
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks(expected, os.path.join(data, 'index'))
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_model_index():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
