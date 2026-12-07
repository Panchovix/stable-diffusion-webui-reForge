import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules import sd_hijack, shared, ui_extra_networks_textual_inversion

    def make_emb(name):
        return types.SimpleNamespace(
            name=name,
            filename=f"/tmp/{name}.pt",
            shorthash="abcd1234",
            hash="deadbeef",
        )

    fake_db = types.SimpleNamespace(
        word_embeddings={"emb_ok": make_emb("emb_ok"), "emb_dup": make_emb("emb_dup")},
        skipped_embeddings={"emb_skip": make_emb("emb_skip"), "emb_dup": make_emb("emb_dup")},
        embedding_dirs={},
    )
    fake_hijack = types.SimpleNamespace(embedding_db=fake_db)

    page = ui_extra_networks_textual_inversion.ExtraNetworksPageTextualInversion()
    page.find_preview = lambda *a, **kw: None
    page.find_description = lambda *a, **kw: ""

    checks = {}
    checks["textual_inversion_show_all defaults to False"] = (
        shared.opts.data_labels["textual_inversion_show_all"].default is False
    )

    with mock.patch.object(sd_hijack, "model_hijack", fake_hijack):
        with mock.patch.dict(shared.opts.data, {"textual_inversion_show_all": False}):
            items_default = [item["name"] for item in page.list_items()]
            skip_filtered = page.create_item("emb_skip", enable_filter=True)
            skip_unfiltered = page.create_item("emb_skip", enable_filter=False)

        with mock.patch.dict(shared.opts.data, {"textual_inversion_show_all": True}):
            items_all = [item["name"] for item in page.list_items()]

    checks["default False hides skipped_embeddings in list_items and enable_filter=True"] = (
        items_default == ["emb_ok", "emb_dup"]
        and skip_filtered is None
        and skip_unfiltered is not None
        and skip_unfiltered["name"] == "emb_skip"
    )
    checks["textual_inversion_show_all=True lists word_embeddings and skipped_embeddings without duplicates"] = (
        items_all == ["emb_ok", "emb_dup", "emb_skip"]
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


def test_ti_show_all():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
