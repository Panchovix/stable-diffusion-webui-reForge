import glob
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = []
# class, diffusion model, text encoder files, the text encoder comfy builds from them with the CLIP type of the hints
IMAGE = [
    ('Flux2', 'flux-2-klein-4b.safetensors', ('qwen_3_4b.safetensors',), 'flux.klein_te'),
    ('ZImage', 'zimage_turbo_w4a4.safetensors', ('qwen_3_4b.safetensors',), 'z_image.te'),
    ('ZImagePixelSpace', 'zeta-chroma-base-x0-pixel-no-dino-1024.safetensors', ('qwen_3_4b.safetensors',), 'z_image.te'),
    ('Flux', 'flux1-dev-kontext_fp8_scaled.safetensors', ('clip_l.safetensors', 't5xxl_fp8_e4m3fn_scaled.safetensors'), 'flux.flux_clip'),
    ('Chroma', 'Chroma1-HD-fp8mixed.safetensors', ('t5xxl_fp8_e4m3fn_scaled.safetensors',), 'pixart_t5.pixart_te'),
    ('ChromaRadiance', 'chroma-radiance-x0.safetensors', ('t5xxl_fp8_e4m3fn_scaled.safetensors',), 'pixart_t5.pixart_te'),
    ('PixArtAlpha', 'pixart-alpha-xl-2-1024-ms_transformer_fp32.safetensors', ('t5xxl_fp8_e4m3fn_scaled.safetensors',), 'pixart_t5.pixart_te'),
    ('PixArtSigma', 'pixart-sigma-xl-2-1024-ms_transformer_fp32.safetensors', ('t5xxl_fp8_e4m3fn_scaled.safetensors',), 'pixart_t5.pixart_te'),
    ('LongCatImage', 'longcat_image_bf16.safetensors', ('qwen_2.5_vl_7b_fp8_scaled.safetensors',), 'longcat_image.te'),
    ('QwenImage', 'qwen_image_fp8_e4m3fn.safetensors', ('qwen_2.5_vl_7b_fp8_scaled.safetensors',), 'qwen_image.te'),
    ('HunyuanImage21', 'hunyuanimage2.1_distilled_fp8_e4m3fn.safetensors', ('qwen_2.5_vl_7b_fp8_scaled.safetensors',), 'hunyuan_image.te'),
    ('HunyuanImage21Refiner', 'hunyuanimage2.1_refiner_fp8_e4m3fn.safetensors', ('qwen_2.5_vl_7b_fp8_scaled.safetensors',), 'hunyuan_image.te'),
    ('QwenImage21', 'qwen_image_2.1_int8_convrot.safetensors', ('qwen3vl_8b_fp8_scaled.safetensors',), 'qwen_image21.te'),
    ('Ideogram4', 'ideogram4_fp8_scaled.safetensors', ('qwen3vl_8b_fp8_scaled.safetensors',), 'ideogram4.te_qwen3vl'),
    ('Boogu', 'boogu_image_edit_nvfp4.safetensors', ('qwen3vl_8b_fp8_scaled.safetensors',), 'boogu.te'),
    ('MageFlow', 'mage_flow_turbo_int8_convrot.safetensors', ('qwen3vl_4b_fp8_scaled.safetensors',), 'mage_flow.te'),
    ('Fibo2', 'fibo2_edit_turbo_int8_convrot.safetensors', ('qwen3vl_4b_fp8_scaled.safetensors',), 'fibo2.te'),
    ('JoyImage', 'joyai_image_edit_int8_convrot.safetensors', ('qwen3vl_8b_joyimage_edit_int8_convrot.safetensors',), 'joyimage.te'),
    ('PixelDiTT2I', 'pixeldit_1300m_1024px_mxfp8.safetensors', ('gemma_2_2b_it_elm_fp8_scaled.safetensors',), 'pixeldit.pixeldit_te'),
    ('CosmosT2IPredict2', 'cosmos_predict2_2B_t2i.safetensors', ('oldt5_xxl_fp8_e4m3fn_scaled.safetensors',), 'cosmos.te'),
    ('Omnigen2', 'omnigen2_fp16.safetensors', ('qwen_2.5_vl_fp16.safetensors',), 'omnigen2.te'),
    ('MingImage', 'ming_image_0.2_design_int8_convrot.safetensors', ('ming_image_0.2_ling_mini_2.0_w4a8.safetensors',), 'ming_image.te'),
    ('Lens', 'lens_mxfp8.safetensors', ('gpt_oss_20b_nvfp4.safetensors',), 'gpt_oss.lens_te'),
    ('ErnieImage', 'ernie-image-turbo.safetensors', ('ministral-3-3b.safetensors',), 'ernie.te'),
    ('Kandinsky5Image', 'kandinsky5lite_t2i.safetensors', ('qwen_2.5_vl_7b_fp8_scaled.safetensors', 'clip_l.safetensors'), 'kandinsky5.te'),
    ('Lumina2', 'NewBie-Image-Exp0.1-bf16.safetensors', ('gemma_3_4b_it_bf16.safetensors', 'jina_clip_v2_bf16.safetensors'), 'newbie.te'),
]
ROWS = IMAGE
# the diffusion models built on the meta device from their header: class, file name choices, arch, model type
BUILT = [('Flux2', ('flux-2-klein-4b.safetensors',), 'dit', 'FLUX'), ('ZImage', ('z_image_turbo_bf16.safetensors', 'zimage_turbo_w4a4.safetensors'), 'dit', 'FLOW')]
PIXEL_SPACE = {'ZImagePixelSpace', 'PixelDiTT2I', 'PiD', 'ChromaRadiance', 'HiDreamO1', 'SenseNovaU15'}


def find(name):
    for folder in FOLDERS:
        found = sorted(p for p in glob.glob(os.path.join(folder, name)) + glob.glob(os.path.join(folder, '*', name)) if os.path.isfile(p))
        if found:
            return found[0]
    return None


def header_state_dict(path):
    import torch
    import comfy.utils
    from modules_forge import model_index
    with open(path, 'rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(model_index.read_exact(f, size))
    metadata = header.pop('__metadata__', None) or {}
    sd = {k: torch.empty(v['shape'], dtype=comfy.utils._TYPES.get(v['dtype'], torch.uint8), device='meta') for k, v in header.items()}
    return sd, metadata, model_index.Values(path, 8 + size, header, sd)


class Picked(Exception):
    pass


class NoClip:
    def __init__(self, target, **kwargs):
        raise Picked(target)


def picked_text_encoder(paths, family):
    # the clip target comfy.sd picks for these files and the CLIP type of the family, without building the encoder
    import comfy.sd
    from modules_forge import role_loader
    loaded = [header_state_dict(path) for path in paths]
    clip = comfy.sd.CLIP
    comfy.sd.CLIP = NoClip
    try:
        with loaded[0][2]:
            comfy.sd.load_text_encoder_state_dicts([sd for sd, _, _ in loaded], clip_type=role_loader.clip_type(family))
    except Picked as e:
        return role_loader.module_name(e.args[0].clip)
    finally:
        comfy.sd.CLIP = clip
    return None


def built(path):
    import torch
    import comfy.model_detection
    import comfy.utils
    from modules_forge import families
    sd, metadata, values = header_state_dict(path)
    prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    unet = comfy.utils.state_dict_prefix_replace(dict(sd), {prefix: ''}, filter_keys=True) or sd
    config = values.detect(unet, '', metadata)
    with torch.device('meta'):
        model = config.get_model(unet, '', device=torch.device('meta'))
    return families.describe(config, model=model), sum(p.numel() for p in model.diffusion_model.parameters())


def run_checks():
    import torch
    import comfy.sd
    import comfy.supported_models
    from modules_forge import families, family_hints, model_index, role_loader

    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    described = {name: families.describe(cls) for name, cls in by_name.items()}
    checks = {}
    checks['smoke_verified is a descriptor field, false for every class until its smoke window'] = all(f.smoke_verified is False for f in described.values())
    checks['the image classes on disk have a label and their smoke flag in the hints'] = all('label' in family_hints.HINTS.get(cls, {}) and family_hints.HINTS[cls].get('smoke_verified') is False for cls, *_ in IMAGE if cls != 'Flux2')
    checks['kind image by hint for the image classes with a 3D latent'] = all(described[n].kind == 'image' and described[n].frames_rule is None for n in ('QwenImage', 'JoyImage', 'MingImage', 'CosmosT2IPredict2', 'HunyuanImage21Refiner'))
    checks['pixel space: exactly the classes with an RGB latent at full size'] = {n for n, f in described.items() if role_loader.pixel_space(f)} == PIXEL_SPACE
    vae = comfy.sd.VAE(sd={'pixel_space_vae': torch.tensor(1.0)})
    checks['the pixel space VAE of the role loader takes and gives RGB at full size'] = (vae.latent_channels, vae.downscale_ratio, vae.upscale_ratio, vae.latent_dim) == (3, 1, 1, 2)

    seen, skipped = [], []
    for cls, dit, tes, expected in ROWS:
        family = described[cls]
        path = find(dit)
        if path is None:
            skipped.append(dit)
        else:
            entry = model_index.scan(path)
            seen.append(entry.get('cls') == cls and entry.get('role') in ('diffusion_model', 'checkpoint'))
            print('detected', dit, entry.get('role'), entry.get('cls'))
        paths = [find(name) for name in tes]
        if None in paths:
            skipped += [name for name, p in zip(tes, paths) if p is None]
            continue
        found = picked_text_encoder(paths, family)
        print('text encoder', cls, family.clip_type, ' + '.join(tes), '->', found, '(expects', family.te_expected, ')')
        seen.append(found == expected and found in (role_loader.expected_text_encoders(family) or (found,)))
    for name in sorted(set(skipped)):
        print('skip: not found', name)
    if seen:
        checks['the diffusion models on disk detect as their class, and their text encoder files load as the encoder of the family with the CLIP type of the hints'] = all(seen)

    for cls, names, arch, model_type in BUILT:
        path = next((p for p in map(find, names) if p is not None), None)
        if path is None:
            print('skip: not found', ' or '.join(names))
            continue
        family, count = built(path)
        print('built', cls, os.path.basename(path), family.arch, family.model_type, f'{count / 1e9:.2f}B parameters')
        checks[f'{cls}: built on the meta device from the header of {os.path.basename(path)}'] = (family.cls, family.arch, family.model_type, family.caps['flow']) == (cls, arch, model_type, True) and count > 1e9
    return checks


def main():
    FOLDERS.extend(os.path.abspath(x) for x in sys.argv[1:])
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module('modules.processing')
        checks = run_checks()
    for name, ok in checks.items():
        print('ok  ' if ok else 'FAIL', name)
    print('OK' if all(checks.values()) else 'FAIL')
    return 0 if all(checks.values()) else 1


def test_families_smoke():
    result = subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ['OK'], result.stdout + result.stderr


if __name__ == '__main__':
    sys.exit(main())
