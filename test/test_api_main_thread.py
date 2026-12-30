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
    from modules import progress, scripts, shared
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
        "bad image": (api.Api.img2imgapi, lambda: models.StableDiffusionImg2ImgProcessingAPI(prompt="x", steps=1, init_images=["x"])),
    }
    offloaded, small, threads, lifecycle, decodes, leftovers = [], [], [], [], [], []
    fail = set()
    decode = api.decode_base64_to_image

    def decode_image(encoding):
        decodes.append((threading.current_thread(), api_inst.queue_lock.locked()))
        return decode(encoding)

    def generate(p, *args):
        threads.append(threading.current_thread())
        if "generate" in fail:
            raise ValueError("boom")
        # the previous request left weights in RAM, this one loads them (freeing the copy) and offloads again
        offloaded.clear()
        for _ in range(WEIGHTS):
            offloaded.append(torch.ones(WEIGHT_BYTES, dtype=torch.uint8))
            small.append(bytes(512))
        return types.SimpleNamespace(images=[], js=lambda: "{}")

    runner.run = generate
    stop = threading.Event()
    results, errors, unexpected = [], [], []

    def request(name, selectable, expected, idle):
        route, body = routes[name]
        api_inst.get_selectable_script = lambda *args: (runner if selectable else None, None)
        try:
            route(api_inst, body())
            results.append((name, selectable))
        except Exception as e:
            message = str(getattr(e, "detail", e))
            if message == expected:
                errors.append(message)
            else:
                unexpected.append(e)
        finally:
            idle.set()
        # a request worker stays in the pool with its arena
        stop.wait()

    def send(name, selectable=False, expected=None):
        idle = threading.Event()
        threading.Thread(target=request, args=(name, selectable, expected, idle), daemon=True).start()
        assert idle.wait(60), "the request did not finish"
        if expected:
            leftovers.append((list(progress.pending_tasks), progress.current_task))

    memory = []

    def client():
        try:
            for name in ("txt2img", "img2img"):
                send(name)
                send(name, selectable=True)
            for step, message in (("generate", "boom"), ("build", "no model")):
                fail.add(step)
                send("txt2img", expected=message)
                send("img2img", expected=message)
                fail.clear()
            send("bad image", expected="Invalid encoded image")
            for _ in range(12):
                send("txt2img")
                gc.collect()
                memory.append(anonymous_rss())
        except Exception as e:
            unexpected.append(e)
        finally:
            stop.set()
            main_thread.async_run(sys.exit)

    def new_p(**kwargs):
        if "build" in fail:
            raise ValueError("no model")
        lifecycle.append(threading.current_thread())
        p = mock.MagicMock()
        p.close = lambda: lifecycle.append(threading.current_thread())
        return p

    patches = [
        mock.patch.object(api, "decode_base64_to_image", decode_image),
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
    if unexpected:
        raise unexpected[0]

    growth = None if not memory or memory[0] is None else (memory[-1] - memory[0]) / (WEIGHTS * WEIGHT_BYTES)
    if growth is not None:
        print(f"RAM kept after 12 offloads: +{growth:.2f} times the weights")
    return {
        "txt2img and img2img answer, with and without a selectable script": len(results) == 16 and len(set(results)) == 4,
        "every generation runs on the main thread": len(threads) == 18 and all(t is threading.main_thread() for t in threads),
        "the model is read and p is closed on the main thread too": len(lifecycle) == 36 and all(t is threading.main_thread() for t in lifecycle),
        "the original error reaches the request": errors == ["boom", "boom", "no model", "no model", "Invalid encoded image"],
        "a failed request leaves no pending or current task": leftovers == [([], None)] * 5,
        "img2img decodes on the request thread, under the queue lock": len(decodes) == 5 and all(t is not threading.main_thread() and locked for t, locked in decodes),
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
