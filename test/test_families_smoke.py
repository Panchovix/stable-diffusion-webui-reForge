import glob
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import types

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
UMT5 = ('umt5_xxl_fp8_e4m3fn_scaled.safetensors',)
VIDEO = [
    ('WAN22_T2V', 'Wan2_2-TI2V-5B_fp8_e5m2_scaled_KJ.safetensors', UMT5, 'wan.te'),
    ('WAN21_T2V', 'wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors', UMT5, 'wan.te'),
    ('WAN21_CausalAR_T2V', 'causal_forcing-framewise.safetensors', UMT5, 'wan.te'),
    ('WAN21_Vace', 'wan2.1_vace_1.3B_fp16.safetensors', UMT5, 'wan.te'),
    ('HunyuanVideo', 'hunyuan_video_720_cfgdistill_fp8_e4m3fn.safetensors', ('llava_llama3_fp8_scaled.safetensors', 'clip_l.safetensors'), 'hunyuan_video.hunyuan_video_clip'),
    ('HunyuanVideo15', 'hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors', ('qwen_2.5_vl_7b_fp8_scaled.safetensors', 'byt5_small_glyphxl_fp16.safetensors'), 'hunyuan_image.te'),
    ('Kandinsky5', 'kandinsky5lite_t2v_sft_5s.safetensors', ('qwen_2.5_vl_7b_fp8_scaled.safetensors', 'clip_l.safetensors'), 'kandinsky5.te'),
    ('CosmosT2V', 'Cosmos-1_0-Diffusion-7B-Text2World.safetensors', ('oldt5_xxl_fp8_e4m3fn_scaled.safetensors',), 'cosmos.te'),
    ('GenmoMochi', 'mochi_preview_fp8_scaled.safetensors', ('t5xxl_fp8_e4m3fn_scaled.safetensors',), 'genmo.mochi_te'),
    ('LTXV', 'ltx-video-2b-v0.9.5.safetensors', ('t5xxl_fp8_e4m3fn_scaled.safetensors',), 'genmo.mochi_te', 'lt.LTXVT5Tokenizer'),
    ('PAN2', 'pan2_int8_convrot.safetensors', ('qwen3.5_9b_bf16.safetensors',), 'pan2.te'),
    ('CogVideoX_Inpaint', 'void_pass1.safetensors', ('t5xxl_fp8_e4m3fn_scaled.safetensors',), 'cogvideo.cogvideo_te'),
]
AUDIO = [
    ('ACEStep15', 'acestep_v1.5_turbo.safetensors', ('qwen_0.6b_ace15.safetensors', 'qwen_1.7b_ace15.safetensors'), 'ace15.te'),
    ('MiniMaxMusic3', 'minimax_music3_dit_fp16.safetensors', ('minimax_music3_text_encoder_pruned_int8_convrot.safetensors',), 'minimax_music.MiniMaxMusic3TEModel'),
    ('StableAudio', 'stable-audio-open-1.0.safetensors', ('t5-base.safetensors',), 'sa_t5.SAT5Model'),
    ('StableAudio3', 'stable_audio_3_small_music.safetensors', ('t5gemma_b_b_ul2.safetensors',), 'sa3.SAT5GemmaModel'),
]
# classes that do not generate from a prompt and a file of each on disk, or None
OTHER = {
    'SAM3': None, 'SAM31': 'sam3.1_multiplex_fp16.safetensors', 'RT_DETR_v4': 'rt_detr_v4-x-hgnet_fp16.safetensors', 'DepthAnything3': None,
    'LotusD': 'lotus-depth-d-v1-1.safetensors', 'Trellis2': 'trellis_2_int8_convrot.safetensors', 'Hunyuan3Dv2': 'hunyuan3d-dit-v2_fp16.safetensors',
    'Hunyuan3Dv2_1': 'hunyuan_3d_v2.1.safetensors', 'Hunyuan3Dv2mini': 'hunyuan3d-dit-v2-mini_fp16.safetensors', 'TripoSplat': 'triposplat_fp16.safetensors',
    'SV3D_u': None, 'SV3D_p': None, 'Direct3DV3': None, 'Direct3DV3_1_1': None, 'SeedVR2': 'seedvr2_3b_mxfp8.safetensors',
    'PiD': 'pid_flux1_1024_to_4096_4step_bf16.safetensors', 'SD_X4Upscaler': 'x4-upscaler-ema.safetensors',
    'WAN22_RelayVSR': 'relayvsr_x2_lightx2v_int8_convrot.safetensors', 'HunyuanVideo15_SR_Distilled': 'hunyuanvideo1.5_720p_sr_distilled_fp8_scaled.safetensors',
    'KandinskyImageSR': None,
}
AUDIO_CLASSES = {'StableAudio', 'StableAudio3', 'ACEStep', 'ACEStep15', 'AceMusicFlash', 'MiniMaxMusic3', 'YuE2'}
# audio classes whose hints declare an audio_latent recipe: txt2img goes on to sampling
AUDIO_TXT2IMG = {'StableAudio', 'StableAudio3', 'ACEStep', 'ACEStep15', 'AceMusicFlash', 'MiniMaxMusic3', 'YuE2'}
# classes whose smoke window matched ComfyUI: 33 image and 12 video
SMOKE_VERIFIED = {
    'Chroma', 'ChromaRadiance', 'LongCatImage', 'PixelDiTT2I', 'Ideogram4', 'MageFlow', 'QwenImage21', 'QwenImage', 'HunyuanImage21', 'CosmosT2IPredict2',
    'MingImage', 'Omnigen2', 'Lens', 'ErnieImage', 'ZImagePixelSpace', 'ZImage', 'Boogu', 'JoyImage', 'Fibo2', 'Flux', 'FluxInpaint', 'Kandinsky5Image', 'Lumina2',
    'AuraFlow', 'FluxSchnell', 'HunyuanDiT', 'PixArtSigma', 'PixArtAlpha', 'SD3', 'HunyuanDiT1', 'SenseNovaU15', 'Flux3', 'HiDreamO1',
    'WAN22_T2V', 'WAN21_T2V', 'WAN21_CausalAR_T2V', 'WAN21_FlowRVS', 'WAN21_Vace', 'HunyuanVideo', 'HunyuanVideo15', 'Kandinsky5', 'CosmosT2V', 'GenmoMochi', 'PAN2', 'LTXV',
}
ROWS = IMAGE + VIDEO + AUDIO
# the diffusion models built on the meta device from their header: class, file name choices, arch, model type
BUILT = [('Flux2', ('flux-2-klein-4b.safetensors',), 'dit', 'FLUX'), ('ZImage', ('z_image_turbo_bf16.safetensors', 'zimage_turbo_w4a4.safetensors'), 'dit', 'FLOW')]
PIXEL_SPACE = {'ZImagePixelSpace', 'PixelDiTT2I', 'PiD', 'ChromaRadiance', 'HiDreamO1', 'SenseNovaU15'}


def write_safetensors(path, keys):
    header = json.dumps({key: {'dtype': 'F16', 'shape': [1], 'data_offsets': [2 * i, 2 * i + 2]} for i, key in enumerate(keys)}).encode()
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(header)) + header + bytes(2 * len(keys)))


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
        return role_loader.module_name(e.args[0].clip), role_loader.module_name(e.args[0].tokenizer)
    finally:
        comfy.sd.CLIP = clip
    return None, None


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
    from modules_forge import families, family_hints, model_index, native_pipeline, role_loader

    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    described = {name: families.describe(cls) for name, cls in by_name.items()}
    checks = {}
    checks['smoke_verified is a descriptor field, true exactly for the 33 image and 12 video classes whose smoke window passed'] = len(SMOKE_VERIFIED) == 45 and {n for n, f in described.items() if f.smoke_verified is True} == SMOKE_VERIFIED and all(f.smoke_verified is False for n, f in described.items() if n not in SMOKE_VERIFIED)
    checks['the image, video and audio classes on disk have a label and their smoke flag in the hints'] = all('label' in family_hints.HINTS.get(cls, {}) and family_hints.HINTS[cls].get('smoke_verified') is (cls in SMOKE_VERIFIED) for cls, *_ in ROWS if cls != 'Flux2')
    checks['every Wan class of the pin takes the WAN text encoder type'] = all(family_hints.CLIPTYPE.get(n) == 'WAN' for n in described if n.startswith('WAN') and described[n].kind != 'other')
    checks['audio: kind audio for the audio classes, ACE-Step by hint on its 2D latent'] = {n for n, f in described.items() if f.kind == 'audio'} == AUDIO_CLASSES
    stops = {}
    for name in sorted(AUDIO_CLASSES):
        # without a VAE or with an init latent anything past the stop raises something else
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=described[name], forge_objects=None), init_latent=object(), resize_mode=0)
        txt2img = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=described[name], forge_objects=None), init_latent=None)
        first = (lambda: native_pipeline.generate(txt2img)) if name in AUDIO_TXT2IMG else (lambda: native_pipeline.empty_latent(described[name], 1, 64, 64))
        for path, run in (('txt2img', first), ('img2img', lambda: native_pipeline.init_latent(p, None)), ('generate', lambda: native_pipeline.generate(p))):
            try:
                run()
            except Exception as e:
                stops[name, path] = str(e) if isinstance(e, NotImplementedError) else repr(e)
    print('audio stops:', stops)

    def stop(n):
        return f'native pipeline not implemented yet for audio models ({described[n].label}, {n})'

    checks['audio: txt2img, img2img and inpaint stop before sampling with a message that names the family and its class, except txt2img of the classes with an audio_latent recipe'] = (
        all(stops.get((n, path)) == stop(n) for n in AUDIO_CLASSES for path in ('txt2img', 'img2img', 'generate') if not (n in AUDIO_TXT2IMG and path == 'txt2img')))
    checks['audio: txt2img of Stable Audio Open and 3, ACE-Step 1.0 and 1.5, ACE Music v1 Flash, MiniMax Music 3 and YuE2 goes past the stop, an audio class that still stops in txt2img declares no audio_latent recipe'] = all(
        stops.get((n, 'txt2img')) is not None and 'native pipeline not implemented yet' not in stops[n, 'txt2img'] and native_pipeline.stop_audio(described[n], txt2img=True) is None
        and native_pipeline.audio_latent_recipe(described[n]) is not None for n in AUDIO_TXT2IMG) and not any(native_pipeline.audio_latent_recipe(described[n]) for n in AUDIO_CLASSES - AUDIO_TXT2IMG)
    checks['kind image by hint for the image classes with a 3D latent'] = all(described[n].kind == 'image' and described[n].frames_rule is None for n in ('QwenImage', 'JoyImage', 'MingImage', 'CosmosT2IPredict2', 'HunyuanImage21Refiner'))
    checks['pixel space: exactly the classes with an RGB latent at full size'] = {n for n, f in described.items() if role_loader.pixel_space(f)} == PIXEL_SPACE
    vae = comfy.sd.VAE(sd={'pixel_space_vae': torch.tensor(1.0)})
    checks['the pixel space VAE of the role loader takes and gives RGB at full size'] = (vae.latent_channels, vae.downscale_ratio, vae.upscale_ratio, vae.latent_dim) == (3, 1, 1, 2)

    other = {n for n, f in described.items() if f.kind == 'other'}
    checks['kind other: exactly the classes without a prompt to image, video or audio use'] = other == set(OTHER)
    for name in sorted(OTHER):
        f = described[name]
        checks[f'{name}: kind other, rejected with its label and what it is'] = f.kind == 'other' and bool(f.label) and f.rejected.endswith(', which reForge does not load') and f.clip_type is None
    index = model_index.index
    model_index.index = lambda *args, **kwargs: {name: {'cls': name, 'file': name, 'path': name} for name in sorted(OTHER) + ['Chroma', 'WAN22_T2V', 'SDXL']}
    try:
        listed = [entry['cls'] for entry in model_index.diffusion_models()]
    finally:
        model_index.index = index
    checks['the diffusion model list leaves out the rejected classes and the A1111 ones'] = listed == ['Chroma', 'WAN22_T2V']
    refused = []
    for name, filename in sorted(OTHER.items()):
        path = find(filename) if filename else None
        if filename and path is None:
            print('skip: not found', filename)
        if path is None:
            continue
        reason = role_loader.rejection(path)
        print('rejected', filename, '->', reason)
        try:
            role_loader.reject(path)
            raised = None
        except RuntimeError as e:
            raised = str(e)
        refused.append(reason == f'{described[name].label} ({name}): {described[name].rejected}' and raised == f'{filename}: {reason}')
    if refused:
        checks['the files on disk of those classes are rejected at load with the class, its label and what it is'] = all(refused)

    # a header with the two keys ComfyUI detects TripoSplat by, next to a file of no class, in models/Stable-diffusion
    from modules import sd_models, shared
    tiny, plain = (os.path.join(sd_models.model_path, name) for name in ('tiny_triposplat.safetensors', 'plain.safetensors'))
    os.makedirs(sd_models.model_path, exist_ok=True)
    write_safetensors(tiny, ('cam_out_layer.weight', 'repo_layers.0.final_map.weight'))
    write_safetensors(plain, ('x',))
    reason = role_loader.rejection(tiny)
    try:
        role_loader.reject(tiny)
        raised = None
    except RuntimeError as e:
        raised = str(e)
    print('synthetic TripoSplat:', model_index.scan(tiny).get('cls'), '->', raised)
    checks['a TripoSplat header is rejected at load with the class, its label and what it is'] = model_index.scan(tiny).get('cls') == 'TripoSplat' and reason == f"TripoSplat (TripoSplat): {described['TripoSplat'].rejected}" and raised == f'tiny_triposplat.safetensors: {reason}'
    titles = {}
    for on in (True, False):
        shared.opts.set('dit_checkpoints', on)
        sd_models.list_models()
        titles[on] = {os.path.basename(info.filename) for info in sd_models.checkpoints_list.values()}
    shared.opts.set('dit_checkpoints', True)
    print('checkpoint list with the setting on and off:', titles)
    checks['with "List diffusion models as checkpoints" the checkpoint list leaves out a rejected checkpoint in models/Stable-diffusion, without it the list does not read the classes'] = titles == {True: {'plain.safetensors'}, False: {'plain.safetensors', 'tiny_triposplat.safetensors'}}
    checks['the classes that generate are not rejected'] = not any(described[n].rejected for n, *_ in ROWS)

    seen, skipped = [], []
    for cls, dit, tes, expected, *tokenizer in ROWS:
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
        found, words = picked_text_encoder(paths, family)
        print('text encoder', cls, family.clip_type, ' + '.join(tes), '->', found, words, '(expects', family.te_expected, ')')
        seen.append(found == expected and found in (role_loader.expected_text_encoders(family) or (found,)) and tokenizer in ([], [words]))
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
