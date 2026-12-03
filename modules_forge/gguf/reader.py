import collections
import os
import struct
import warnings

import torch

TEXT_ARCHS = ('qwen3',)
PREFIX = 'model.diffusion_model.'
ORIG_SHAPE = 'comfy.gguf.orig_shape.'
TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K',
         16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64',
         28: 'F64', 29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4', 40: 'NVFP4', 41: 'Q1_0'}
FILE_TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1', 10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L', 14: 'Q4_K_S', 15: 'Q4_K_M',
              16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K', 19: 'IQ2_XXS', 20: 'IQ2_XS', 21: 'Q2_K_S', 22: 'IQ3_XS', 23: 'IQ3_XXS', 24: 'IQ1_S', 25: 'IQ4_NL', 26: 'IQ3_S',
              27: 'IQ3_M', 28: 'IQ2_S', 29: 'IQ2_M', 30: 'IQ4_XS', 31: 'IQ1_M', 32: 'BF16', 36: 'TQ1_0', 37: 'TQ2_0', 38: 'MXFP4_MOE', 39: 'NVFP4', 40: 'Q1_0'}
META_DTYPES = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
STRING, ARRAY = 8, 9
SMALL_ARRAY = 16


def read_exact(f, size):
    data = bytearray()
    while len(data) < size:
        chunk = f.read(size - len(data))
        if not chunk:
            raise ValueError('the file ends before the expected bytes')
        data += chunk
    return bytes(data)


def header(path):
    with open(path, 'rb', buffering=0) as f:
        def unpack(fmt):
            return struct.unpack('<' + fmt, read_exact(f, struct.calcsize('<' + fmt)))

        def string():
            return read_exact(f, unpack('Q')[0]).decode('utf-8', 'replace')

        def value(kind):
            if kind == STRING:
                return string()
            if kind in SCALARS:
                return unpack(SCALARS[kind])[0]
            if kind != ARRAY:
                raise ValueError(f'unknown GGUF value type {kind}')
            item, count = unpack('IQ')
            if item in SCALARS and count <= SMALL_ARRAY:
                return unpack(f'{count}{SCALARS[item]}')
            for _ in range(count if item in (STRING, ARRAY) else 0):
                if item == STRING:
                    f.seek(unpack('Q')[0], os.SEEK_CUR)
                else:
                    value(ARRAY)
            if item in SCALARS:
                f.seek(count * struct.calcsize(SCALARS[item]), os.SEEK_CUR)
            elif item not in (STRING, ARRAY):
                raise ValueError(f'unknown GGUF value type {item}')
            return None

        magic, version, count, kv_count = struct.unpack('<4sIQQ', read_exact(f, 24))
        if magic != b'GGUF' or version not in (2, 3):
            raise ValueError(f'not a GGUF v2 or v3 file (magic {magic!r}, version {version})')
        kv = {}
        for _ in range(kv_count):
            key = string()
            kv[key] = value(unpack('I')[0])
        tensors = {}
        for _ in range(count):
            name = string()
            dims = unpack('I')[0]
            shape = unpack(f'{dims}Q')
            kind, offset = unpack('IQ')
            original = kv.get(ORIG_SHAPE + name)
            tensors[name] = {'shape': list(original) if isinstance(original, tuple) else list(reversed(shape)), 'type': kind, 'offset': offset}
        alignment = kv.get('general.alignment') or 32
        end = f.tell()
    return {'version': version, 'arch': kv.get('general.architecture'), 'kv': kv, 'tensors': tensors, 'data_offset': end + (-end % alignment)}


def strip_prefix(names):
    return PREFIX if any(name.startswith(PREFIX) for name in names) else ''


def type_name(kind):
    return TYPES.get(kind, str(kind))


def types(info):
    return dict(collections.Counter(type_name(t['type']) for t in info['tensors'].values()).most_common())


def label(kv, kinds):
    if kv.get('general.file_type') in FILE_TYPES:
        return FILE_TYPES[kv['general.file_type']]
    counts = collections.Counter(int(kind) for kind in kinds if kind is not None)
    quantized = [kind for kind, _ in counts.most_common() if kind not in META_DTYPES]
    return type_name(quantized[0] if quantized else next(iter(counts), 0))


def meta_state_dict(info):
    prefix = strip_prefix(info['tensors'])
    return {name[len(prefix):]: torch.empty(t['shape'], dtype=META_DTYPES.get(t['type'], torch.uint8), device='meta') for name, t in info['tensors'].items() if name.startswith(prefix)}


def detect(info):
    import comfy.model_detection
    import comfy.sd
    from modules_forge.gguf import remap
    if info['arch'] in TEXT_ARCHS:
        te_model = comfy.sd.detect_te_model(remap.text_encoder(meta_state_dict(info), info['arch']))
        return {'role': 'text_encoder', 'te_model': te_model.name, 'prefix': ''} if te_model is not None else {'role': 'unknown', 'prefix': None}
    try:
        config = comfy.model_detection.model_config_from_unet(meta_state_dict(info), '', False, {})
    except Exception:
        config = None
    if config is not None:
        return {'role': 'diffusion_model', 'cls': type(config).__name__, 'prefix': strip_prefix(info['tensors'])}
    return {'role': 'unknown', 'prefix': None}


def load(path):
    from modules_forge.gguf import require
    gguf = require(path)
    from modules_forge.gguf import dequant, ops
    info = header(path)
    reader = gguf.GGUFReader(path)
    prefix = strip_prefix(tensor.name for tensor in reader.tensors)
    sd = {}
    for tensor in reader.tensors:
        if not tensor.name.startswith(prefix):
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
            data = torch.from_numpy(tensor.data)
        shape = torch.Size(info['tensors'][tensor.name]['shape'])
        if tensor.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            data = data.view(*shape)
        weight = ops.GGMLTensor(data, tensor_type=tensor.tensor_type, tensor_shape=shape)
        if len(shape) <= 1 and tensor.tensor_type == gguf.GGMLQuantizationType.BF16:
            weight = dequant.dequantize_tensor(weight, dtype=torch.float32)
        sd[tensor.name[len(prefix):]] = weight
    quantized = {k: v for k, v in sd.items() if dequant.is_quantized(v)}
    if quantized:
        sd[max(quantized, key=lambda k: quantized[k].numel())].is_largest_weight = True
    return sd, {k: v for k, v in info['kv'].items() if isinstance(v, (str, int, float, bool))}


def load_text_encoder(path):
    from modules_forge.gguf import dequant, remap
    sd, metadata = load(path)
    arch = metadata.get('general.architecture')
    if arch not in TEXT_ARCHS:
        raise RuntimeError(f"{os.path.basename(path)}: GGUF text encoders of architecture {arch!r} are not supported, only {', '.join(TEXT_ARCHS)}")
    return remap.text_encoder(sd, arch, lambda weight: dequant.dequantize_tensor(weight, dtype=torch.float16)), metadata
