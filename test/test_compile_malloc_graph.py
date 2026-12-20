"""Dynamo must not trace Comfy's CUDA allocation recorder, even in MOSS blocks."""
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def run():
    import torch
    import comfy.memory_management as memory
    import comfy.model_management as mm
    import comfy.model_prefetch as prefetch
    import comfy.ops
    from comfy.ldm.moss_image.model import MOSSImage
    from modules_forge import torch_compile as tc

    torch.manual_seed(901)
    model = MOSSImage(dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=32,
                      latent_channels=16, dtype=torch.float32, device='cpu', operations=comfy.ops.disable_weight_init)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=.06)
    x, t, context = torch.randn(1, 16, 4, 6), torch.tensor([.55]), torch.randn(1, 7, 32)
    with torch.no_grad():
        expected = model(x, t, context)

    stream = torch.Stream(device='cpu')
    assert not hasattr(stream, 'cuda_stream')

    def record(current, *args):
        # Same handle lookup as comfy_aimdo without calling its native allocator.
        return current.cuda_stream

    tc.install_malloc_graph_guard()
    original = prefetch.malloc_graph_begin
    tc.install_malloc_graph_guard()
    assert prefetch.malloc_graph_begin is original

    with torch.no_grad(), mock.patch.object(mm, 'is_device_cuda', lambda _: True), \
            mock.patch.object(mm, 'current_stream', lambda _: stream), \
            mock.patch.object(memory, 'aimdo_enabled', True), \
            mock.patch.object(prefetch, '_warmup_blas', lambda _: None), \
            mock.patch.object(prefetch.comfy_aimdo.malloc_graph, 'record', record), \
            mock.patch.object(prefetch.args, 'disable_comfy_compiler', False):
        assert prefetch.malloc_graph_enabled(x.device)
        try:
            prefetch.malloc_graph_begin(x.device)
        except AttributeError as exc:
            assert 'cuda_stream' in str(exc)
        else:
            raise AssertionError('eager calls must still reach the original recorder')

        compiled = torch.compile(model, backend='eager')
        for _ in range(2):
            torch.testing.assert_close(compiled(x, t, context), expected)
        assert not prefetch.MALLOC_GRAPHS
        print('PASS compiled MOSS with a generic stream, eager recorder unchanged')

        def inner(value):
            assert not prefetch.malloc_graph_enabled(value.device)
            prefetch.malloc_graph_begin(value.device)
            result = value + 1
            prefetch.malloc_graph_end()
            return result

        parent = mock.Mock(_comfy_active=True)
        with mock.patch.dict(prefetch.MALLOC_GRAPHS, {threading.get_ident(): parent}):
            torch.testing.assert_close(torch.compile(inner, backend='eager', fullgraph=True)(x), x + 1)
            assert parent._comfy_active and not parent.mock_calls
            prefetch.malloc_graph_end()
            parent.pop.assert_called_once()
        with mock.patch.object(prefetch.args, 'disable_comfy_compiler', True):
            assert not prefetch.malloc_graph_enabled(x.device)
            prefetch.malloc_graph_begin(x.device)
        print('PASS compiled calls preserve an enclosing eager graph and honor the explicit opt-out')


def test_compile_malloc_graph():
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
        run()
    print('OK')
