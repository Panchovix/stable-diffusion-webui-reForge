import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def write_header(path, metadata, modules):
    header = {}
    end = 0
    for stem, down_suffix, up_suffix, inputs, outputs in modules:
        for suffix, shape in ((down_suffix, [4, inputs]), (up_suffix, [outputs, 4])):
            start = end
            end += shape[0] * shape[1] * 2
            header[stem + suffix] = {"dtype": "F16", "shape": shape, "data_offsets": [start, end]}
    if metadata:
        header["__metadata__"] = metadata
    payload = json.dumps(header).encode()
    with path.open("wb") as file:
        file.write(len(payload).to_bytes(8, "little"))
        file.write(payload)
        file.truncate(file.tell() + end)


def run_checks(data):
    import comfy.supported_models
    import network
    import networks
    import ui_extra_networks_lora
    from modules import cache, sd_models, shared
    from modules_forge import families
    from scripts.lora_script import create_lora_json

    def peft(stem, inputs, outputs):
        return stem, ".lora_A.weight", ".lora_B.weight", inputs, outputs

    def kohya(stem, inputs, outputs):
        return stem, ".lora_down.weight", ".lora_up.weight", inputs, outputs

    anima_core = (
        peft("diffusion_model.blocks.0.cross_attn.k_proj", 1024, 2048),
        peft("diffusion_model.blocks.0.mlp.layer1", 2048, 8192),
    )
    connector = (peft("diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj", 1024, 1024),)
    sd1 = (kohya("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k", 768, 640),)
    sd2 = (peft("diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_v", 1024, 640),)
    sdxl = (peft("unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.processor.to_k", 2048, 640),)
    sdxl_refiner = (peft("unet.up_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v", 1280, 1536),)
    unknown = (peft("other_model.q_proj", 1024, 1024),)
    fmt = {"format": "pt"}

    files = {
        "sd1": (fmt, sd1, "SD1", "SD1"),
        "sd2": ({}, sd2, "SD2", "SD2"),
        "sdxl": (fmt, sdxl, "SDXL", "SDXL"),
        "sdxl_refiner": (fmt, sdxl_refiner, "SDXL", "SDXL"),
        "anima": (fmt, anima_core + connector, "Unknown", "Anima"),
        "shared": (fmt, anima_core, "Unknown", None),
        "ambiguous": (fmt, sd1 + sd2, "Unknown", None),
        "incompatible": (fmt, anima_core + unknown, "Unknown", None),
        "partial_shared": (fmt, anima_core[:1], "Unknown", None),
        "wrong_connector": (fmt, (peft(connector[0][0], 1024, 768),), "Unknown", None),
        "not_actually_anima": (fmt, unknown, "Unknown", None),
        "explicit_wins": ({"ss_base_model_version": "sdxl_base_v1-0"}, anima_core + connector, "SDXL", "SDXL"),
        "explicit_native": ({"modelspec.architecture": "anima-1.0/lora"}, unknown, "Unknown", "Anima"),
        "explicit_sd2": ({"ss_v2": "True"}, unknown, "SD2", "SD2"),
        "explicit_sd1": ({"modelspec.architecture": "stable-diffusion-v1/lora"}, unknown, "SD1", "SD1"),
    }
    model_dir = Path(data, "models", "Lora")
    model_dir.mkdir(parents=True, exist_ok=True)
    metadata_cache = cache.cache("safetensors-metadata")
    for name, (metadata, modules, _, _) in files.items():
        path = model_dir / f"{name}.safetensors"
        write_header(path, metadata, modules)
        if name == "anima":
            metadata_cache["lora/" + name] = {"mtime": path.stat().st_mtime, "value": fmt}
        elif name == "shared":
            metadata_cache["lora/" + name] = {"mtime": path.stat().st_mtime, "value": {}}

    with mock.patch.object(sd_models, "read_metadata_from_safetensors",
                           wraps=sd_models.read_metadata_from_safetensors) as read:
        networks.list_available_networks()
        assert read.call_count == len(files), read.call_args_list
        networks.list_available_networks()
        assert read.call_count == len(files), read.call_args_list

    for name, (metadata, _, sd_version, family) in files.items():
        item = networks.available_networks[name]
        assert (item.sd_version.name, item.family) == (sd_version, family), name
        assert item.metadata == metadata, name
        assert create_lora_json(item)["metadata"] == metadata, name

    shared_lora = networks.available_networks["shared"]
    assert shared_lora._compatible_families == ("Anima", "CosmosT2IPredict2", "CosmosI2VPredict2")
    assert not networks.available_networks["partial_shared"]._compatible_families
    assert not networks.available_networks["incompatible"]._compatible_families

    page = ui_extra_networks_lora.ExtraNetworksPageLora()
    anima_model = SimpleNamespace(family=families.describe(comfy.supported_models.Anima))
    cosmos_model = SimpleNamespace(family=families.describe(comfy.supported_models.CosmosT2IPredict2))
    flux_model = SimpleNamespace(family=families.describe(comfy.supported_models.Flux))
    sdxl_model = SimpleNamespace(is_sdxl=True)
    page.read_user_metadata = lambda item: item.update({"user_metadata": {"sd version": "Unknown"} if item["name"] == "anima" else {}})
    with mock.patch.dict(shared.opts.data, {
        "lora_show_all": False,
        "lora_hide_unknown_for_versions": ["Anima"],
    }), mock.patch.object(ui_extra_networks_lora, "_filter_model", return_value=anima_model) as model:
        assert page.create_item("anima") is not None
        assert page.create_item("shared") is not None
        assert page.create_item("partial_shared") is None
        assert page.create_item("ambiguous") is None
        assert page.create_item("explicit_wins") is None
        model.return_value = cosmos_model
        assert page.create_item("shared") is not None
        assert page.create_item("anima") is None
        model.return_value = flux_model
        assert page.create_item("shared") is None
        assert page.create_item("anima") is None
        model.return_value = sdxl_model
        assert page.create_item("shared") is None
        assert page.create_item("sdxl") is not None
        assert page.create_item("sd1") is None

    # With deferred loading, the selected and loaded families change at
    # different times. Only changes that affect card visibility need a redraw.
    moss_model = SimpleNamespace(family=families.describe(comfy.supported_models.MOSSImage))
    with mock.patch.dict(shared.opts.data, lora_show_all=False, lora_preset_filter=False,
                         lora_hide_unknown_for_versions=[], sd_model_checkpoint="moss"), \
            mock.patch.object(sd_models.model_data, "sd_model", None), \
            mock.patch.object(sd_models, "load_model", side_effect=AssertionError("unexpected load")):
        initial = page.cards_revision
        sd_models.model_data.sd_model = moss_model
        moss = page.cards_revision
        assert moss != initial and page.create_item("anima") is None
        shared.opts.data["sd_model_checkpoint"] = "anima"
        assert page.cards_revision == moss
        sd_models.model_data.sd_model = anima_model
        anima = page.cards_revision
        assert anima != moss and page.create_item("anima") is not None
        shared.opts.data["lora_hide_unknown_for_versions"] = ["Anima"]
        assert page.cards_revision != anima and page.create_item("ambiguous") is None
        shared.opts.data["lora_hide_unknown_for_versions"] = []
        sd_models.model_data.sd_model = moss_model
        assert page.cards_revision == moss
        shared.opts.data["lora_show_all"] = True
        assert page.cards_revision == initial and page.create_item("anima") is not None
        sd_models.model_data.sd_model = sdxl_model
        assert page.cards_revision == initial

    # A cache write can fail after the file has already been read.
    def unavailable_cache(subsection, title, filename, read):
        read()
        raise OSError("cache write failed")

    with mock.patch.object(cache, "cached_data_for_file", side_effect=unavailable_cache), \
         mock.patch.object(sd_models, "read_metadata_from_safetensors",
                           wraps=sd_models.read_metadata_from_safetensors) as read:
        item = network.NetworkOnDisk("anima", str(model_dir / "anima.safetensors"))
        assert item.family == "Anima" and read.call_count == 1

    # Invalidated file entries are replaced after their mtime changes.
    path = model_dir / "shared.safetensors"
    old_mtime = path.stat().st_mtime
    write_header(path, fmt, anima_core + connector)
    os.utime(path, (old_mtime + 1, old_mtime + 1))
    networks.list_available_networks()
    assert networks.available_networks["shared"].family == "Anima"


def main():
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        sys.path.insert(0, str(ROOT / "extensions-builtin" / "Lora"))
        run_checks(data)
    print("OK")


def test_lora_family_detection():
    result = subprocess.run([sys.executable, "-IB", __file__], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    main()
