import base64
import importlib
import io
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
LEGACY_ROOT = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")


def render_openpose_checks():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    for p in (CN_ROOT, LEGACY_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)

    from lib_controlnet.api import controlnet_api

    app = FastAPI()
    controlnet_api(None, app)
    client = TestClient(app)
    checks = {}

    def decode_b64_png(b64):
        raw = b64.split(",", 1)[1] if "," in b64 else b64
        return Image.open(io.BytesIO(base64.b64decode(raw)))

    # 1) Valid people JSON (list and single dict)
    person_pose = {
        "canvas_width": 64,
        "canvas_height": 48,
        "people": [
            {
                "pose_keypoints_2d": [32, 10, 1.0, 32, 20, 1.0] + [0, 0, 0.0] * 16,
                "hand_left_keypoints_2d": [],
                "hand_right_keypoints_2d": [],
                "face_keypoints_2d": [],
            }
        ],
    }
    r_list = client.post("/controlnet/render_openpose_json", json=[person_pose])
    r_dict = client.post("/controlnet/render_openpose_json", json=person_pose)
    img_list = decode_b64_png(r_list.json()["images"][0])
    img_dict = decode_b64_png(r_dict.json()["images"][0])
    checks["POST /controlnet/render_openpose_json renders valid PNG for people list and dict"] = (
        r_list.status_code == 200
        and r_dict.status_code == 200
        and r_list.json()["info"] == "Success"
        and img_list.size == (64, 48)
        and img_dict.size == (64, 48)
        and img_list.getextrema() != ((0, 0), (0, 0), (0, 0))
    )

    # 2) Animals JSON
    animal_pose = {
        "canvas_width": 80,
        "canvas_height": 60,
        "animals": [
            [40, 20, 1.0, 40, 30, 1.0] + [0, 0, 0.0] * 18
        ],
    }
    r_animal = client.post("/controlnet/render_openpose_json", json=[animal_pose])
    img_animal = decode_b64_png(r_animal.json()["images"][0])
    checks["POST /controlnet/render_openpose_json renders valid PNG for animals JSON"] = (
        r_animal.status_code == 200
        and r_animal.json()["info"] == "Success"
        and img_animal.size == (80, 60)
    )

    # 3) Empty list and malformed payloads return 422
    r_empty = client.post("/controlnet/render_openpose_json", json=[])
    r_empty_dict = client.post("/controlnet/render_openpose_json", json={})
    r_trunc = client.post(
        "/controlnet/render_openpose_json",
        json={"canvas_width": 64, "canvas_height": 48, "people": [{"pose_keypoints_2d": [1.0, 2.0]}]},
    )
    r_bad_width = client.post(
        "/controlnet/render_openpose_json",
        json={"canvas_width": "a", "canvas_height": 48, "people": []},
    )
    checks["POST /controlnet/render_openpose_json returns 422 on empty or malformed pose payloads"] = (
        r_empty.status_code == 422
        and r_empty_dict.status_code == 422
        and r_trunc.status_code == 422
        and r_bad_width.status_code == 422
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = render_openpose_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_controlnet_render_openpose():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
