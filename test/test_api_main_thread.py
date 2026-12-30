"""API generations must run on the main thread like the web UI ones: offloaded weights land in the
glibc malloc arena of the thread that moves them, and every other thread keeps its own freed copy."""
import gc
import importlib
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
WEIGHTS = 64
WEIGHT_BYTES = 4 * 1024 * 1024


def anonymous_rss():
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return None
    line = next((line for line in status.splitlines() if line.startswith("RssAnon:")), None)
    return int(line.split()[1]) * 1024 if line else None


def run_checks():
    import torch
    from modules import scripts, shared
    from modules.api import api, models
    from modules_forge import main_thread

    runner = types.SimpleNamespace(scripts=[], alwayson_scripts=[], selectable_scripts=[])
    api_inst = types.SimpleNamespace(
        queue_lock=threading.Lock(),
        apply_infotext=lambda *args, **kwargs: None,
        init_script_args=lambda *args, **kwargs: [],
        default_script_arg_txt2img=[],
        default_script_arg_img2img=[],
    )
    routes = {
        "txt2img": (api.Api.text2imgapi, lambda: models.StableDiffusionTxt2ImgProcessingAPI(prompt="x", steps=1)),
        "img2img": (api.Api.img2imgapi, lambda: models.StableDiffusionImg2ImgProcessingAPI(prompt="x", steps=1, init_images=[IMAGE])),
    }
    offloaded, small, threads, lifecycle = [], [], [], []
    fail = []

    def generate(p, *args):
        threads.append(threading.current_thread())
        if fail:
            raise ValueError("boom")
        # the previous request left weights in RAM, this one loads them (freeing the copy) and offloads again
        offloaded.clear()
        for _ in range(WEIGHTS):
            offloaded.append(torch.ones(WEIGHT_BYTES, dtype=torch.uint8))
            small.append(bytes(512))
        return types.SimpleNamespace(images=[], js=lambda: "{}")

    runner.run = generate
    stop = threading.Event()
    results, errors = {}, {}

    def request(name, selectable, idle):
        route, body = routes[name]
        api_inst.get_selectable_script = lambda *args: (runner if selectable else None, None)
        try:
            results.setdefault((name, selectable), []).append(route(api_inst, body()))
        except ValueError as e:
            errors.setdefault((name, selectable), []).append(e)
        finally:
            idle.set()
        # a request worker stays in the pool with its arena
        stop.wait()

    def send(name, selectable=False):
        idle = threading.Event()
        threading.Thread(target=request, args=(name, selectable, idle), daemon=True).start()
        assert idle.wait(60), "the request did not finish"

    memory = []

    def client():
        try:
            for name in routes:
                send(name)
                send(name, selectable=True)
            fail.append(True)
            send("txt2img")
            fail.clear()
            for _ in range(12):
                send("txt2img")
                gc.collect()
                memory.append(anonymous_rss())
        finally:
            stop.set()
            main_thread.async_run(sys.exit)

    def new_p(**kwargs):
        lifecycle.append(threading.current_thread())
        p = mock.MagicMock()
        p.close = lambda: lifecycle.append(threading.current_thread())
        return p

    patches = [
        mock.patch.object(api, "process_images", generate),
        mock.patch.object(scripts, "scripts_txt2img", runner),
        mock.patch.object(scripts, "scripts_img2img", runner),
        mock.patch.object(shared, "state", mock.MagicMock()),
        mock.patch.object(api, "StableDiffusionProcessingTxt2Img", new_p),
        mock.patch.object(api, "StableDiffusionProcessingImg2Img", new_p),
    ]
    for patch in patches:
        patch.start()
    threading.Thread(target=client, daemon=True).start()
    try:
        main_thread.loop()
    except SystemExit:
        pass
    for patch in patches:
        patch.stop()

    growth = None if not memory or memory[0] is None else (memory[-1] - memory[0]) / (WEIGHTS * WEIGHT_BYTES)
    if growth is not None:
        print(f"RAM kept after 12 offloads: +{growth:.2f} times the weights")
    return {
        "txt2img and img2img answer, with and without a selectable script": len(results) == 4 and set(errors) <= {("txt2img", False)},
        "every generation runs on the main thread": len(threads) == 17 and all(t is threading.main_thread() for t in threads),
        "the model is read and p is closed on the main thread too": len(lifecycle) == 34 and all(t is threading.main_thread() for t in lifecycle),
        "the original error reaches the request": [str(e) for e in errors.get(("txt2img", False), [])] == ["boom"],
        "offloaded weights do not pile up in RAM": growth is None or growth < 1,
    }


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_api_main_thread():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
