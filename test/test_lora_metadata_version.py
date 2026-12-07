import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import network
    import networks
    import ui_extra_networks_lora
    from modules import sd_models, shared

    page = ui_extra_networks_lora.ExtraNetworksPageLora()
    editor = page.create_user_metadata_editor(None, "txt2img")

    with gr.Blocks():
        editor.create_extra_default_items_in_left_column()

    checks = {}
    checks["select_sd_version dropdown includes Pony7 and allow_custom_value=True"] = (
        [c[0] if isinstance(c, tuple) else c for c in editor.select_sd_version.choices]
        == ["SD1", "SD2", "SDXL", "Illustrious", "Noob", "PonyXL", "Pony7", "Unknown"]
        and editor.select_sd_version.allow_custom_value is True
    )

    def make_lora(name, sd_ver):
        return types.SimpleNamespace(
            name=name,
            filename=f"/tmp/{name}.safetensors",
            shorthash="abc123",
            metadata={},
            sd_version=sd_ver,
            family=None,
            get_alias=lambda: name,
            hash="deadbeef",
        )

    fake_loras = {
        "ponyxl_case": make_lora("ponyxl_case", network.SdVersion.SDXL),
        "illustrious_lora": make_lora("illustrious_lora", network.SdVersion.SDXL),
        "pony7_lora": make_lora("pony7_lora", network.SdVersion.Unknown),
        "unset_lora": make_lora("unset_lora", network.SdVersion.SD1),
    }
    fake_user_meta = {
        "ponyxl_case": {"sd version": "ponyXL"},
        "illustrious_lora": {"sd version": "Illustrious"},
        "pony7_lora": {"sd version": "Pony7"},
        "unset_lora": {},
    }

    page.find_preview = lambda *a, **kw: None
    page.find_embedded_preview = lambda *a, **kw: None
    page.find_description = lambda *a, **kw: ""
    page.read_user_metadata = lambda item: item.update({"user_metadata": dict(fake_user_meta[item["name"]])})
    editor.get_user_metadata = lambda name: dict(fake_user_meta[name])
    editor.get_metadata_table = lambda name: []
    editor.get_card_preview = lambda name: ""

    sdxl_model = types.SimpleNamespace(is_sdxl=True, is_sd2=False, is_sd1=False)

    with mock.patch.dict(networks.available_networks, fake_loras, clear=True), \
         mock.patch.object(sd_models.model_data, "sd_model", sdxl_model), \
         mock.patch.dict(shared.opts.data, {"lora_show_all": False, "lora_hide_unknown_for_versions": []}):
        items_sdxl = {n: page.create_item(n, i, enable_filter=True) for i, n in enumerate(fake_loras)}

    checks["create_item canonicalizes ponyXL/Illustrious/Pony7 and applies SDXL filter cleanly"] = (
        items_sdxl["ponyxl_case"] is not None
        and items_sdxl["ponyxl_case"]["sd_version"] == "PonyXL"
        and items_sdxl["illustrious_lora"] is not None
        and items_sdxl["illustrious_lora"]["sd_version"] == "Illustrious"
        and items_sdxl["pony7_lora"] is not None
        and items_sdxl["pony7_lora"]["sd_version"] == "Pony7"
        and items_sdxl["unset_lora"] is None
    )

    with mock.patch.dict(networks.available_networks, fake_loras, clear=True), \
         mock.patch.object(sd_models.model_data, "sd_model", sdxl_model), \
         mock.patch.dict(shared.opts.data, {"lora_show_all": True}):
        page.items = {n: page.create_item(n, i, enable_filter=True) for i, n in enumerate(fake_loras)}

    # Even if cached item has autodetected SDXL, put_values_into_components reads saved user_metadata
    page.items["ponyxl_case"]["sd_version"] = "SDXL"
    res_ponyxl = editor.put_values_into_components("ponyxl_case")
    res_illus = editor.put_values_into_components("illustrious_lora")
    res_pony7 = editor.put_values_into_components("pony7_lora")
    res_unset = editor.put_values_into_components("unset_lora")

    checks["put_values_into_components displays saved sd version and falls back when unset"] = (
        res_ponyxl[5] == "PonyXL"
        and res_illus[5] == "Illustrious"
        and res_pony7[5] == "Pony7"
        and res_unset[5] == "SD1"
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


def test_lora_metadata_version():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
