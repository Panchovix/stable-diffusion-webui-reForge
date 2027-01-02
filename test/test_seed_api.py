"""Exercise both generation endpoints and the seed script without loading a checkpoint."""
import base64
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Lock
from unittest.mock import patch
from zlib import crc32

ROOT = Path(__file__).resolve().parents[1]


def check_routes():
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from modules import infotext_utils, processing, scripts
    from modules.api import api
    from modules.processing_scripts.seed import ScriptSeed

    app = FastAPI()
    instance = api.Api.__new__(api.Api)
    instance.queue_lock = Lock()
    image = base64.b64encode((ROOT / "test/test_files/img2img_basic.png").read_bytes()).decode()
    text, variation = "montaña, 42", "azul5"
    seed, subseed = crc32(text.encode()), crc32(variation.encode())
    info = (
        f"cat\nSteps: 10, Sampler: Euler, Seed: {seed}, Seed text: {json.dumps(text, ensure_ascii=False)}, "
        f'Variation seed: {subseed}, Variation seed text: "{variation}", Variation seed strength: 0.5'
    )

    seen = []

    def generate(p):
        assert p.is_api and p.scripts_setup_complete
        assert isinstance(p.seed, int) and isinstance(p.subseed, int)
        seen.append((p.seed_text, p.subseed_text))
        return processing.Processed(p, [], seed=p.seed, subseed=p.subseed)

    for tab, endpoint in (("txt2img", instance.text2imgapi), ("img2img", instance.img2imgapi)):
        runner = scripts.ScriptRunner()
        script = ScriptSeed()
        script.filename = "seed.py"
        script.tabname = tab
        script.is_img2img = tab == "img2img"
        script.alwayson = True
        runner.alwayson_scripts.append(script)
        with gr.Blocks():
            runner.create_script_ui(script)
        assert script.controls
        setattr(instance, "default_script_arg_" + tab, [0] + [control.value for control in script.controls])
        infotext_utils.paste_fields[tab] = {"fields": runner.infotext_fields}
        path = "/sdapi/v1/" + tab
        app.add_api_route(path, endpoint, methods=["POST"])
        base = {"init_images": [image]} if script.is_img2img else {}

        with patch.object(scripts, "scripts_" + tab, runner), \
                patch.object(api, "process_images", generate), \
                patch.object(api.main_thread, "run_and_wait_result", lambda fn, *args: fn(*args)), \
                TestClient(app) as client:
            def post(**body):
                response = client.post(path, json={**base, **body})
                assert response.status_code == 200, response.text
                result = response.json()
                params = result["parameters"]
                assert "seed_text" not in params and "subseed_text" not in params
                output = json.loads(result["info"])
                return (params["seed"], params["subseed"]), [output["seed"], output["subseed"], *seen.pop()]

            expected = ((text, variation), [seed, subseed, text, variation])
            assert post(seed=text, subseed=variation, subseed_strength=0.5) == expected
            assert post(infotext=info) == expected
            manual = 'cat\nSteps: 10, Sampler: Euler, Seed: "montaña, 42", Variation seed: azul5, Variation seed strength: 0.5'
            assert post(infotext=manual) == expected
            assert post(seed=19, infotext=info) == ((19, variation), [19, subseed, None, variation])
            assert post(seed=0, subseed=42, seed_text="ignored") == ((0, 42), [0, 42, None, None])
            large = 2**53 + 1
            numeric = ((large, 0), [large, 0, None, None])
            assert post(seed=large, subseed=0) == numeric
            assert post(seed=str(large), subseed="0") == numeric
            assert post(infotext=info.replace(str(seed), str(large)).replace(str(subseed), "0")) == numeric
            assert post(seed="", subseed="-1") == ((-1, -1), [-1, -1, None, None])
            assert post() == ((-1, -1), [-1, -1, None, None])
            assert client.post(path, json={**base, "seed": [1, 2]}).status_code == 422


def test_seed_api():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        check_routes()
