import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cache_checks():
    from modules import initialize_util, script_callbacks, sd_hijack, sd_models, sd_text_encoder, sd_vae, shared
    from modules_forge import forge_loader, role_loader

    calls = []

    def checkpoint(title):
        return types.SimpleNamespace(title=title, filename=f'/models/{title}.safetensors', sha256=None, is_safetensors=True)

    def model(title, **load_settings):
        info = checkpoint(title)
        m = types.SimpleNamespace(filename=info.filename, sd_checkpoint_info=info, forge_objects=types.SimpleNamespace(), weights_info={'selected': shared.opts.sd_unet_dtype})
        if load_settings:
            m.load_settings = load_settings
        return m

    def fresh_load(timer, checkpoint_info, state_dict, metadata):
        calls.append(('load', checkpoint_info.title))
        return model(checkpoint_info.title)

    def text_encoder(label):
        def option(family, info, fallback=True):
            calls.append(('te', fallback))
            if isinstance(label, Exception):
                raise label
            return types.SimpleNamespace(label=label)
        return option

    def run(cached, title, settings, native=None, vae=None, active=None, vae_file='/models/VAE/sdxl_vae.safetensors'):
        # native: the text encoder label role_loader resolves for a native family (or the error it raises), None for an A1111 checkpoint
        calls.clear()
        loaded = list(cached)
        family = types.SimpleNamespace(name='family') if native else None
        out = io.StringIO()
        with mock.patch.object(sd_models.model_data, 'loaded_sd_models', loaded), mock.patch.object(sd_models.model_data, 'sd_model', active), \
                mock.patch.object(sd_models.model_data, 'set_sd_model', lambda m, already_loaded=False: calls.append(('set', m.sd_checkpoint_info.title if m is not None else None, already_loaded))), \
                mock.patch.object(sd_models, 'complete_model_teardown', lambda m: calls.append(('teardown', m.sd_checkpoint_info.title))), \
                mock.patch.object(sd_models, 'force_memory_deallocation', lambda: None), mock.patch.object(sd_models, 'get_empty_cond', lambda m: None), \
                mock.patch.object(sd_models, 'get_checkpoint_state_dict', lambda info, timer: ({}, None)), \
                mock.patch.object(forge_loader, 'load_model_for_a1111', fresh_load), mock.patch.object(role_loader, 'reject', lambda path: None), \
                mock.patch.object(role_loader, 'native_diffusion_model', lambda path: family), \
                mock.patch.object(role_loader, 'text_encoder_option', text_encoder(native)), \
                mock.patch.object(sd_vae, 'reload_vae_weights', vae or (lambda m: calls.append(('vae', m.sd_checkpoint_info.title)))), \
                mock.patch.object(sd_vae, 'delete_base_vae', lambda: None), mock.patch.object(sd_vae, 'clear_loaded_vae', lambda: None), \
                mock.patch.object(sd_vae, 'resolve_vae', lambda filename: types.SimpleNamespace(vae=vae_file, tuple=lambda: (vae_file, 'specified in settings'))), \
                mock.patch.object(sd_vae, 'load_vae', lambda m, vae_file, vae_source: None), \
                mock.patch.object(script_callbacks, 'model_loaded_callback', lambda m: None), mock.patch.object(sd_text_encoder, 'apply_text_encoder', lambda: None), \
                mock.patch.dict(shared.opts.data, dict(settings, sd_checkpoints_limit=3)), contextlib.redirect_stdout(out):
            result = sd_models.load_model(checkpoint(title))
            return result, list(calls), list(loaded), out.getvalue()

    checks = {}
    a, b = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic'), model('b', sd_unet_dtype='bf16', sd_text_encoder='Automatic')
    result, seen, loaded, _ = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic'})
    checks['model cache: a loaded checkpoint with the dtype and text encoder of the settings is reused, moved to the front, not torn down, its VAE setting resolved again once'] = (
        result is a and loaded == [a, b] and seen == [('set', 'a', True), ('vae', 'a')] and a.load_settings['vae_file'] == '/models/VAE/sdxl_vae.safetensors')

    result, seen, loaded, _ = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic'})
    checks['model cache: switching back to a checkpoint whose VAE setting resolves to the file recorded for it, also one it rejected, does not load the VAE again'] = (
        result is a and seen == [('set', 'a', True)])

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='TE: clip_l', vae_file=None)
    result, seen, loaded, printed = run([a, b], 'a', {'sd_unet_dtype': 'bf16', 'sd_text_encoder': 'Automatic'}, active=a)
    checks['model cache: the active checkpoint is reused without comparing its load settings or resolving its VAE, as on every generation and with override_settings'] = (
        result is a and loaded == [a, b] and seen == [('set', 'a', True)] and 'Reloading' not in printed)

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic')
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'bf16', 'sd_text_encoder': 'Automatic'})
    checks['model cache: a checkpoint loaded with sd_unet_dtype fp16 while the setting is bf16 is torn down and loaded again (#504), the new model is first in the list'] = (
        result is not a and result.sd_checkpoint_info.title == 'a' and loaded == [result, b] and seen[:2] == [('teardown', 'a'), ('load', 'a')] and ('vae', 'a') not in seen
        and result.load_settings == {'sd_unet_dtype': 'bf16', 'sd_text_encoder': 'Automatic', 'sd_text_encoder_dtype': 'Automatic', 'sd_vae_dtype': 'Automatic',
                                     'attention_kernel': 'Automatic', 'torch_compile_capable': False, 'vae_file': '/models/VAE/sdxl_vae.safetensors'}
        and 'Reloading a: it was loaded with sd_unet_dtype fp16, the setting is now bf16' in printed)

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic')
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'TE: clip_l'})
    checks['model cache: an A1111 checkpoint loaded with another text encoder setting is torn down and loaded again, the new model is first in the list'] = (
        result is not a and loaded == [result, b] and seen[:2] == [('teardown', 'a'), ('load', 'a')]
        and 'Reloading a: it was loaded with text encoder Automatic, the setting is now TE: clip_l' in printed)

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', sd_text_encoder_dtype='fp32')
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', 'sd_text_encoder_dtype': 'bf16'})
    checks['model cache: a checkpoint loaded with another sd_text_encoder_dtype is torn down and loaded again'] = (
        result is not a and loaded == [result, b] and seen[:2] == [('teardown', 'a'), ('load', 'a')]
        and 'Reloading a: it was loaded with sd_text_encoder_dtype fp32, the setting is now bf16' in printed)

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', sd_vae_dtype='fp16')
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', 'sd_vae_dtype': 'fp32'})
    checks['model cache: a checkpoint loaded with another sd_vae_dtype is torn down and loaded again'] = (
        result is not a and loaded == [result, b] and seen[:2] == [('teardown', 'a'), ('load', 'a')]
        and 'Reloading a: it was loaded with sd_vae_dtype fp16, the setting is now fp32' in printed)

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', sd_text_encoder_dtype='bf16', sd_vae_dtype='fp32')
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', 'sd_text_encoder_dtype': 'bf16', 'sd_vae_dtype': 'fp32'})
    checks['model cache: a checkpoint loaded with matching sd_text_encoder_dtype and sd_vae_dtype is reused'] = (
        result is a and loaded == [a, b] and ('teardown', 'a') not in seen)

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', attention_kernel='Automatic')
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', 'attention_kernel': 'sage'})
    checks['model cache: a checkpoint loaded with attention_kernel Automatic while the setting is sage is torn down and loaded again, the new model records sage'] = (
        result is not a and loaded == [result, b] and seen[:2] == [('teardown', 'a'), ('load', 'a')] and result.load_settings['attention_kernel'] == 'sage'
        and 'Reloading a: it was loaded with attention_kernel Automatic, the setting is now sage' in printed)

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', attention_kernel='sage')
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', 'attention_kernel': 'sage'})
    checks['model cache: a checkpoint loaded with the attention_kernel of the setting is reused'] = result is a and seen == [('set', 'a', True), ('vae', 'a')] and 'Reloading' not in printed

    # recorded is whether the load can compile without a reload: this CPU process runs without --torch-compile and without dynamic VRAM
    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', attention_kernel='Automatic', torch_compile_capable=False)
    result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', 'torch_compile': 'on'})
    checks['model cache: a checkpoint loaded without compile support while torch_compile is now on is torn down and loaded again, the new model records its support'] = (
        result is not a and loaded == [result, b] and seen[:2] == [('teardown', 'a'), ('load', 'a')] and 'torch_compile_capable' in result.load_settings
        and 'Reloading a: it was loaded without compile support, torch.compile is now on' in printed)

    for name, settings in (('torch_compile on', {'torch_compile': 'on'}), ('torch_compile on with another mode', {'torch_compile': 'on', 'torch_compile_mode': 'reduce-overhead'}),
                           ('torch_compile off', {'torch_compile': 'off'}), ('torch_compile_eager', {'torch_compile': 'on', 'torch_compile_eager': True})):
        a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', torch_compile_capable=True)
        result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', **settings})
        checks[f'model cache: a checkpoint loaded with compile support is reused with {name}, the next generation applies it'] = result is a and seen == [('set', 'a', True), ('vae', 'a')] and 'Reloading' not in printed

    for name, settings in (('torch_compile off', {'torch_compile': 'off'}), ('torch_compile_mode changed while compile is off', {'torch_compile_mode': 'reduce-overhead'}),
                           ('torch_compile Command line without --torch-compile', {'torch_compile': 'Command line'}), ('torch_compile_eager', {'torch_compile_eager': True})):
        a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', torch_compile_capable=False)
        result, seen, loaded, printed = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic', **settings})
        checks[f'model cache: a checkpoint loaded without compile support is reused when {name}, nothing would compile'] = result is a and seen == [('set', 'a', True), ('vae', 'a')] and 'Reloading' not in printed

    def onchange(active, settings):
        reloads = []
        out = io.StringIO()
        with mock.patch.object(sd_models.model_data, 'sd_model', active), mock.patch.object(sd_models, 'reload_model_weights', lambda forced_reload=False: reloads.append(forced_reload)), \
                mock.patch.dict(shared.opts.data, settings), contextlib.redirect_stdout(out):
            initialize_util.reload_model_for_compile_change()
        return reloads, out.getvalue()

    def loaded_model(capable):
        m = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic', torch_compile_capable=capable)
        m.forge_objects_original = types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace(compile_capable=capable)))
        return m

    reload_line = 'Reloading a: it was loaded without compile support, torch.compile is now on\n'
    checks['onchange: the active model reloads once when torch_compile turns on and it was loaded without compile support, never for off or a new mode'] = (
        onchange(loaded_model(False), {'torch_compile': 'on'}) == ([True], reload_line) and onchange(loaded_model(True), {'torch_compile': 'on'}) == ([], '')
        and onchange(loaded_model(False), {'torch_compile': 'off'}) == ([], '') and onchange(loaded_model(False), {'torch_compile_mode': 'reduce-overhead'}) == ([], '')
        and onchange(None, {'torch_compile': 'on'}) == ([], ''))

    a = model('a', sd_unet_dtype='Automatic', sd_text_encoder='TE: qwen_3_06b_base')
    same, same_seen, _, _ = run([b, a], 'a', {'sd_unet_dtype': 'Automatic', 'sd_text_encoder': 'Automatic'}, native='TE: qwen_3_06b_base')
    other, other_seen, other_loaded, _ = run([b, a], 'a', {'sd_unet_dtype': 'Automatic', 'sd_text_encoder': 'TE: qwen_3_4b'}, native='TE: qwen_3_4b')
    checks['model cache: a native family compares the text encoder it resolves, Automatic resolving to the loaded one is reused, another one is torn down and loaded again'] = (
        same is a and same_seen == [('te', False), ('set', 'a', True), ('vae', 'a')]
        and other is not a and other_loaded == [other, b] and other_seen[:3] == [('te', False), ('teardown', 'a'), ('load', 'a')])

    a = model('a', sd_unet_dtype='Automatic', sd_text_encoder='TE: qwen_3_06b_base')
    result, seen, loaded, _ = run([b, a], 'a', {'sd_unet_dtype': 'Automatic', 'sd_text_encoder': 'TE: clip_l'}, native=RuntimeError('sd_text_encoder TE: clip_l is a clip_l text encoder'))
    checks['model cache: a native family whose text encoder setting does not resolve keeps the loaded one, without the fallback notice and without raising'] = (
        result is a and loaded == [a, b] and seen == [('te', False), ('set', 'a', True), ('vae', 'a')])

    a = model('a')
    result, seen, loaded, _ = run([b, a], 'a', {'sd_unet_dtype': 'bf16', 'sd_text_encoder': 'TE: clip_l'})
    checks['model cache: a loaded checkpoint without recorded load settings is reused as before'] = result is a and loaded == [a, b] and seen == [('set', 'a', True), ('vae', 'a')]

    def failing_vae(m):
        calls.append(('vae', m.sd_checkpoint_info.title))
        raise RuntimeError('the VAE does not fit')

    a = model('a', sd_unet_dtype='fp16', sd_text_encoder='Automatic')
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        result, seen, loaded, _ = run([b, a], 'a', {'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'Automatic'}, vae=failing_vae)
    checks['model cache: an error resolving the VAE of a reused checkpoint is shown and the checkpoint is still reused'] = (
        result is a and loaded == [a, b] and seen == [('set', 'a', True), ('vae', 'a')] and 'loading the VAE of a: RuntimeError' in err.getvalue())

    db = types.SimpleNamespace(expected_shape=None, get_expected_shape=lambda: None)
    stored = {}
    a, b = model('a'), model('b')
    a.base_vae, a.loaded_vae_file = None, None
    b.base_vae, b.loaded_vae_file = {'decoder': 'base of b'}, '/models/VAE/x.safetensors'
    with mock.patch.object(sd_hijack.model_hijack, 'embedding_db', db), mock.patch.object(sd_models.model_data, 'sd_model', None), \
            mock.patch.object(sd_vae, 'base_vae', None), mock.patch.object(sd_vae, 'loaded_vae_file', None), mock.patch.object(sd_vae, 'checkpoint_info', None):
        sd_models.model_data.set_sd_model(b, already_loaded=True)
        stored['b'] = sd_vae.checkpoint_info, sd_vae.base_vae
        sd_models.model_data.set_sd_model(a, already_loaded=True)
        stored['a'] = sd_vae.checkpoint_info
        a.first_stage_model = types.SimpleNamespace(state_dict=lambda: {'decoder': 'base of a'})
        sd_vae.store_base_vae(a)
        stored['stored'] = sd_vae.checkpoint_info, sd_vae.base_vae
    checks['model cache: a reused checkpoint without a stored base VAE gets its own stored by the next VAE load, so Automatic can restore it'] = (
        stored['b'] == (b.sd_checkpoint_info, {'decoder': 'base of b'}) and stored['a'] is None and stored['stored'] == (a.sd_checkpoint_info, {'decoder': 'base of a'}))

    # Deferred mode + classic SDXL with incomplete multi-TE selection does not reload for TE, while still reconciling other load settings
    sdxl_a = model('sdxl_a', sd_unet_dtype='fp16', sd_text_encoder='Automatic')
    sdxl_a.is_sdxl = True
    with mock.patch.object(role_loader, 'is_incomplete_multi_te_selection', return_value=True):
        res_inc, seen_inc, _, _ = run([sdxl_a], 'sdxl_a', {'sd_checkpoint_load_mode': 'Load on Generation', 'sd_unet_dtype': 'fp16', 'sd_text_encoder': 'TE: clip_l'}, active=sdxl_a)
        res_inc_dt, seen_inc_dt, _, _ = run([sdxl_a], 'sdxl_a', {'sd_checkpoint_load_mode': 'Load on Generation', 'sd_unet_dtype': 'bf16', 'sd_text_encoder': 'TE: clip_l'}, active=sdxl_a)
    checks['model cache: deferred classic SDXL skips incomplete multi-TE reload while still reconciling other load settings'] = (
        res_inc is sdxl_a and ('load', 'sdxl_a') not in seen_inc
        and res_inc_dt is not sdxl_a and ('teardown', 'sdxl_a') in seen_inc_dt and ('load', 'sdxl_a') in seen_inc_dt)

    # override_settings with load keys before sd_model_checkpoint never triggers duplicate full loads or full reload on sd_vae_dtype
    from modules import processing, sd_samplers

    def run_override(override_dict, target_title, cached_titles_active_first, restore=False):
        events = []
        ckpts = {t: checkpoint(t) for t in cached_titles_active_first}
        loaded_list = [model(t, sd_unet_dtype='fp16', sd_text_encoder='Automatic', sd_vae_dtype='fp16') for t in cached_titles_active_first]
        active_m = loaded_list[0]

        def _fresh(timer, checkpoint_info, state_dict, metadata):
            events.append(('full_load', checkpoint_info.title))
            m = model(checkpoint_info.title, sd_unet_dtype=shared.opts.sd_unet_dtype, sd_text_encoder=shared.opts.sd_text_encoder, sd_vae_dtype=shared.opts.sd_vae_dtype)
            return m

        def _set_sd_model(m, already_loaded=False):
            sd_models.model_data.sd_model = m

        p_ov = types.SimpleNamespace(
            scripts=None,
            override_settings=dict(override_dict),
            override_settings_restore_afterwards=restore,
        )
        with contextlib.ExitStack() as stack:
            for cm in (
                mock.patch.object(sd_models, 'checkpoints_list', ckpts),
                mock.patch.object(sd_models, 'checkpoint_aliases', ckpts),
                mock.patch.object(sd_models, 'get_closet_checkpoint_match', lambda name: ckpts.get(name)),
                mock.patch.object(sd_models, 'select_checkpoint', lambda: ckpts[shared.opts.sd_model_checkpoint]),
                mock.patch.object(sd_models.model_data, 'loaded_sd_models', loaded_list),
                mock.patch.object(sd_models.model_data, 'sd_model', active_m),
                mock.patch.object(sd_models.model_data, 'set_sd_model', _set_sd_model),
                mock.patch.object(sd_models, 'complete_model_teardown', lambda m: events.append(('teardown', m.sd_checkpoint_info.title))),
                mock.patch.object(sd_models, 'force_memory_deallocation', lambda: None),
                mock.patch.object(sd_models, 'get_empty_cond', lambda m: None),
                mock.patch.object(sd_models, 'get_checkpoint_state_dict', lambda info, timer: ({}, None)),
                mock.patch.object(forge_loader, 'load_model_for_a1111', _fresh),
                mock.patch.object(role_loader, 'reject', lambda path: None),
                mock.patch.object(role_loader, 'native_diffusion_model', lambda path: None),
                mock.patch.object(role_loader, 'is_incomplete_multi_te_selection', lambda m: False),
                mock.patch.object(sd_vae, 'reload_vae_weights', lambda m=None: events.append(('vae_reload',))),
                mock.patch.object(sd_vae, 'reload_vae_dtype', lambda: events.append(('vae_dtype_reload',))),
                mock.patch.object(sd_vae, 'delete_base_vae', lambda: None),
                mock.patch.object(sd_vae, 'clear_loaded_vae', lambda: None),
                mock.patch.object(sd_vae, 'resolve_vae', lambda filename: types.SimpleNamespace(vae=None, tuple=lambda: (None, 'none'))),
                mock.patch.object(sd_vae, 'load_vae', lambda m, vf, vs: None),
                mock.patch.object(script_callbacks, 'model_loaded_callback', lambda m: None),
                mock.patch.object(sd_text_encoder, 'apply_text_encoder', lambda: None),
                mock.patch.object(sd_samplers, 'fix_p_invalid_sampler_and_scheduler', lambda p: None),
                mock.patch.object(processing, 'process_images_inner', lambda p: events.append(('sample', sd_models.model_data.sd_model.sd_checkpoint_info.title))),
                mock.patch.dict(shared.opts.data, {
                    'sd_checkpoint_load_mode': 'Instant',
                    'sd_model_checkpoint': cached_titles_active_first[0],
                    'sd_unet_dtype': 'fp16',
                    'sd_text_encoder': 'Automatic',
                    'sd_vae_dtype': 'fp16',
                    'sd_checkpoints_limit': 3,
                }),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                stack.enter_context(cm)
            processing.process_images(p_ov)
        return events

    ev_active_dtype = run_override({'sd_unet_dtype': 'bf16', 'sd_model_checkpoint': 'a'}, 'a', ['a', 'b'], restore=False)
    ev_active_vae_dt = run_override({'sd_vae_dtype': 'fp32', 'sd_model_checkpoint': 'a'}, 'a', ['a', 'b'], restore=False)
    ev_cached_dtype = run_override({'sd_unet_dtype': 'bf16', 'sd_model_checkpoint': 'b'}, 'b', ['a', 'b'], restore=False)
    checks['override_settings with load key before sd_model_checkpoint reloads active/cached checkpoints at most once and keeps sd_vae_dtype cheap'] = (
        ev_active_dtype.count(('full_load', 'a')) == 1
        and ev_active_vae_dt.count(('full_load', 'a')) == 0
        and ev_active_vae_dt.count(('vae_dtype_reload',)) == 1
        and ev_cached_dtype.count(('full_load', 'b')) == 1
    )
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data, '--no-download-sd-model']
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module('modules.processing')
        checks = cache_checks()
    for name, ok in checks.items():
        print('ok  ' if ok else 'FAIL', name)
    print('OK' if all(checks.values()) else 'FAIL')
    return 0 if all(checks.values()) else 1


def test_model_cache():
    result = subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ['OK'], result.stdout + result.stderr


if __name__ == '__main__':
    sys.exit(main())
