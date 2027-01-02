"""CPU regression tests for batch img2img PNG info parsing and checkpoint overrides."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]


def _write_png_with_info(path: Path, parameters: str | None) -> None:
    img = Image.new("RGB", (16, 16), "red")
    if parameters is not None:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("parameters", parameters)
        img.save(path, pnginfo=meta)
    else:
        img.save(path)


def check_batch_infotext(root: Path) -> None:
    from modules import img2img, shared

    base_ckpt = SimpleNamespace(name="base_model.safetensors", title="base_model.safetensors [aaaa1111]")
    hash_ckpt = SimpleNamespace(name="hash_model.safetensors", title="hash_model.safetensors [deadbeef01]")
    lookup = {
        "base_model.safetensors": base_ckpt,
        "deadbeef01": hash_ckpt,
        "hash_model.safetensors": hash_ckpt,
    }

    def fake_match(search):
        return lookup.get(search) if search else None

    def run_case(images_spec, *, base_override=None, props=None):
        case_dir = root / f"case_{len(list(root.iterdir()))}"
        case_dir.mkdir()
        paths = []
        for idx, params in enumerate(images_spec):
            p_path = case_dir / f"{idx:02d}.png"
            _write_png_with_info(p_path, params)
            paths.append(p_path)

        recorded = []

        def fake_process_images(p):
            recorded.append({
                "prompt": p.prompt,
                "negative_prompt": p.negative_prompt,
                "seed": p.seed,
                "seed_text": getattr(p, "seed_text", None),
                "cfg_scale": p.cfg_scale,
                "sampler_name": p.sampler_name,
                "steps": p.steps,
                "sd_model_checkpoint": p.override_settings.get("sd_model_checkpoint"),
                "has_ckpt_override": "sd_model_checkpoint" in p.override_settings,
            })
            return SimpleNamespace(images=[Image.new("RGB", (16, 16), "blue")], infotexts=["ok"])

        override_settings = {}
        if base_override is not None:
            override_settings["sd_model_checkpoint"] = base_override

        p = SimpleNamespace(
            prompt="base prompt",
            negative_prompt="base neg",
            seed=111,
            subseed=0,
            cfg_scale=7.0,
            sampler_name="Euler",
            steps=20,
            width=16,
            height=16,
            override_settings=override_settings,
            override_settings_restore_afterwards=True,
            n_iter=1,
            batch_size=1,
            outpath_samples=str(case_dir),
            scripts=None,
        )
        all_props = props if props is not None else [
            "Prompt", "Negative prompt", "Seed", "CFG scale", "Sampler", "Steps", "Model hash",
        ]
        with patch.object(img2img, "get_closet_checkpoint_match", side_effect=fake_match), \
                patch.object(img2img, "process_images", side_effect=fake_process_images), \
                patch.object(img2img.modules.scripts, "scripts_img2img", SimpleNamespace(run=lambda _p: None)), \
                patch.dict(shared.opts.data, {"img2img_batch_show_results_limit": -1}):
            inputs = [SimpleNamespace(name=str(path)) for path in paths]
            img2img.process_batch(p, inputs, "", "", (), use_png_info=True, png_info_props=all_props)
        return recorded

    # 1. Valid metadata overrides every supported field.
    res = run_case([
        "extra cat\nNegative prompt: blurry\nSteps: 12, Sampler: DPM++ 2M, CFG scale: 4.5, Seed: 9876, Model hash: deadbeef01",
    ])
    assert res == [{
        "prompt": "base prompt extra cat",
        "negative_prompt": "base neg blurry",
        "seed": 9876,
        "seed_text": None,
        "cfg_scale": 4.5,
        "sampler_name": "DPM++ 2M",
        "steps": 12,
        "sd_model_checkpoint": "hash_model.safetensors",
        "has_ckpt_override": True,
    }], res

    # 2. Invalid / non-numeric / non-finite / non-positive numeric metadata falls back cleanly without crashing.
    bad_cases = [
        "p\nSteps: oops, CFG scale: nope, Seed: not_an_int",
        "p\nSteps: 0, CFG scale: nan, Seed: 12.5",
        "p\nSteps: -7, CFG scale: inf, Seed: , Sampler: Euler",
        "p\nSteps: 3.5, CFG scale: -inf, Seed: 42",
        "p\nSteps: 15, CFG scale: 1e500, Seed: -1",
    ]
    res = run_case(bad_cases)
    assert [(r["steps"], r["cfg_scale"], r["seed"]) for r in res] == [
        (20, 7.0, 111),
        (20, 7.0, 111),
        (20, 7.0, 111),
        (20, 7.0, 42),
        (15, 7.0, -1),
    ], res

    label = 'p\nSteps: 4, Seed: 2754877823, Seed text: "Rinkah-2027", Size: 16x16'
    res = run_case([label, label.replace("2754877823", "2754877824"), None])
    assert [(r["seed"], r["seed_text"]) for r in res] == [
        (2754877823, "Rinkah-2027"), (2754877824, None), (111, None),
    ]
    assert run_case([label], props=["Prompt"])[0]["seed_text"] is None

    # 3. Checkpoint override fallback writes model_info.name (str), never the CheckpointInfo object.
    res = run_case(
        [
            "p\nSteps: 10, Sampler: Euler, Model hash: deadbeef01",
            "p\nSteps: 10, Sampler: Euler, Model hash: unknown999",
            None,
        ],
        base_override="base_model.safetensors",
    )
    assert [r["sd_model_checkpoint"] for r in res] == [
        "hash_model.safetensors",
        "base_model.safetensors",
        "base_model.safetensors",
    ], res
    assert all(isinstance(r["sd_model_checkpoint"], str) for r in res)

    # 4. Without a base override, an earlier image's Model hash override is cleared on later images without one.
    res = run_case([
        "p\nSteps: 10, Sampler: Euler, Model hash: deadbeef01",
        "p\nSteps: 10, Sampler: Euler, CFG scale: 6.5",
    ])
    assert res[0]["sd_model_checkpoint"] == "hash_model.safetensors" and res[0]["has_ckpt_override"]
    assert res[1]["sd_model_checkpoint"] is None and not res[1]["has_ckpt_override"]
    assert res[1]["steps"] == 10 and res[1]["cfg_scale"] == 6.5


def test_img2img_batch_infotext():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [__file__, "--always-cpu", "--skip-prepare-environment", "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        with tempfile.TemporaryDirectory() as scratch:
            check_batch_infotext(Path(scratch))
    print("OK")
