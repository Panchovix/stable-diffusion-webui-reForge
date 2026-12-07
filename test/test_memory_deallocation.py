import importlib
import os
import subprocess
import sys
import tempfile
import weakref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def raised(fn, *args):
    try:
        fn(*args)
        return None
    except Exception as e:
        return f'{type(e).__name__}: {e}'


def run_checks():
    import torch
    from modules import sd_models

    loose = torch.nn.Embedding(1100, 1000).requires_grad_(False)
    module = torch.nn.Sequential(torch.nn.Embedding(1100, 1000)).requires_grad_(False)
    sd_models.force_memory_deallocation()

    checks = {}
    print('weakrefs on loose weight:', len(weakref.getweakrefs(loose.weight)))
    print('weakrefs on module weight:', len(weakref.getweakrefs(module[0].weight)))
    checks['no weak references left on a large CPU weight'] = not weakref.getweakrefs(loose.weight) and not weakref.getweakrefs(module[0].weight)

    error = raised(torch.utils.swap_tensors, loose.weight, torch.empty_like(loose.weight))
    print('swap_tensors:', error)
    checks['swap_tensors accepts the weight'] = error is None

    previous = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        error = raised(module.to, torch.float64)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(previous)
    print('module.to with swapped params:', error)
    checks['module.to swaps the parameters'] = error is None and module[0].weight.dtype == torch.float64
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
        checks = run_checks()
    for name, ok in checks.items():
        print('ok  ' if ok else 'FAIL', name)
    print('OK' if all(checks.values()) else 'FAIL')
    return 0 if all(checks.values()) else 1


def test_memory_deallocation():
    result = subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ['OK'], result.stdout + result.stderr


if __name__ == '__main__':
    sys.exit(main())
