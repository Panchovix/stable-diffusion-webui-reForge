import base64
import importlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
from unittest import mock

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_safetensors_with_metadata(path, metadata_dict):
    header_obj = {
        "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "__metadata__": metadata_dict,
    }
    header_bytes = json.dumps(header_obj).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00\x00\x00\x00")


def run_checks():
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import network
    import ui_extra_networks_lora
    from modules import cache, ui_extra_networks

    checks = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (12, 12), (255, 128, 0))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        st_path = os.path.join(tmpdir, "cover_test.safetensors")
        write_safetensors_with_metadata(
            st_path,
            {
                "ss_output_name": "cover_test",
                "ssmd_cover_images": json.dumps([b64_png]),
            },
        )

        stored_in_cache = {}
        def fake_cached_data_for_file(subsection, title, filename, func):
            res = func()
            stored_in_cache[(subsection, title)] = res
            return res

        with mock.patch.object(cache, "cached_data_for_file", side_effect=fake_cached_data_for_file):
            nod = network.NetworkOnDisk("cover_test", st_path)

        checks["NetworkOnDisk drops ssmd_cover_images from RAM and cache while setting _has_ssmd_cover_images"] = (
            "ssmd_cover_images" not in nod.metadata
            and nod.metadata.get("_has_ssmd_cover_images") is True
            and "ssmd_cover_images" not in stored_in_cache[("safetensors-metadata", "lora/cover_test")]
            and stored_in_cache[("safetensors-metadata", "lora/cover_test")].get("_has_ssmd_cover_images") is True
        )

        page = ui_extra_networks_lora.ExtraNetworksPageLora()
        page.lister.exists = lambda p: p == st_path
        url = page.find_embedded_preview(os.path.join(tmpdir, "cover_test"), "cover_test", nod.metadata)
        checks["find_embedded_preview returns cover-images endpoint URL when _has_ssmd_cover_images is True"] = (
            url == "./sd_extra_networks/cover-images?page=lora&item=cover_test"
        )

        page.metadata = {"cover_test": nod.metadata}
        page.items = {"cover_test": {"name": "cover_test", "filename": st_path}}
        with mock.patch.object(ui_extra_networks, "extra_pages", [page]):
            resp = ui_extra_networks.fetch_cover_images(page="lora", item="cover_test", index=0)

        decoded = Image.open(io.BytesIO(resp.body))
        checks["fetch_cover_images reads ssmd_cover_images from safetensors on demand and serves valid PNG"] = (
            resp.media_type == "image/png"
            and decoded.size == (12, 12)
            and decoded.getpixel((0, 0)) == (255, 128, 0)
        )

        # Legacy cache compatibility: if stale cache entry still has ssmd_cover_images, NetworkOnDisk strips it on load
        def legacy_cached(subsection, title, filename, func):
            return {"ss_output_name": "cover_test", "ssmd_cover_images": json.dumps([b64_png])}

        with mock.patch.object(cache, "cached_data_for_file", side_effect=legacy_cached):
            nod_legacy = network.NetworkOnDisk("cover_test", st_path)
        checks["NetworkOnDisk strips ssmd_cover_images even from pre-existing cache dicts"] = (
            "ssmd_cover_images" not in nod_legacy.metadata
            and nod_legacy.metadata.get("_has_ssmd_cover_images") is True
        )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_lora_ram_and_cover():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
