import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def comments_infotext_checks():
    import torch
    from modules import extra_networks, images, processing, sd_models, sd_unet, shared, shared_items, styles as prompt_styles
    from modules.processing_scripts.comments import ScriptStripComments
    from modules_forge import sampling_link, torch_compile

    checks = {}

    class DummyRunner:
        def __init__(self, alwayson):
            self.alwayson_scripts = alwayson

        def process(self, p):
            for s in self.alwayson_scripts:
                s.process(p)

        def before_process_batch(self, p, **kwargs):
            pass

        def process_batch(self, p, **kwargs):
            pass

        def post_sample(self, p, ps):
            pass

        def postprocess_batch(self, p, x_samples_ddim, batch_number=0):
            pass

        def postprocess_batch_list(self, p, batch_params, batch_number=0):
            pass

        def postprocess_image(self, p, pp):
            pass

        def postprocess_maskoverlay(self, p, ppmo):
            pass

        def postprocess(self, p, res):
            pass

        def __getattr__(self, name):
            return lambda *a, **kw: None

    class DynamicPromptsScript:
        def process(self, p):
            p.all_prompts = [f"dyn_pos_{idx}" for idx in range(len(p.all_prompts))]
            p.all_negative_prompts = [f"dyn_neg_{idx}" for idx in range(len(p.all_negative_prompts))]

    test_style = prompt_styles.PromptStyle(
        name="TestStyle",
        prompt="masterwork, {prompt}",
        negative_prompt="lowres, {prompt}",
    )

    def run_case(prompt, neg, enable_comments, n_iter=1, batch_size=1, extra_scripts=()):
        sampled_prompts = []
        prompt_batches_after = []

        def fake_sample(conditioning=None, unconditional_conditioning=None, seeds=None, subseeds=None, subseed_strength=0.0, prompts=None):
            sampled_prompts.append((list(p.prompts), list(p.negative_prompts)))
            prompt_batches_after.append((p.prompts, list(p.prompts)))
            return torch.zeros((len(prompts), 4, 8, 8), dtype=torch.float32)

        sd_model = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(name_for_extra="dummy", title="dummy", model_name="dummy", shorthash="0000000000"),
            sd_model_hash="0000000000",
            is_sdxl=False,
            is_sd3=False,
            is_sd2=False,
            is_sd1=True,
            forge_objects=types.SimpleNamespace(),
            forge_objects_original=types.SimpleNamespace(shallow_copy=lambda: types.SimpleNamespace()),
            forge_objects_after_applying_lora=types.SimpleNamespace(shallow_copy=lambda: types.SimpleNamespace()),
            fix_dimensions=lambda w, h: (w, h),
        )

        p = processing.StableDiffusionProcessingTxt2Img(
            sd_model=sd_model,
            prompt=prompt,
            negative_prompt=neg,
            styles=["TestStyle"],
            seed=100,
            subseed=200,
            n_iter=n_iter,
            batch_size=batch_size,
            steps=1,
            width=64,
            height=64,
            do_not_save_samples=True,
            do_not_save_grid=True,
        )
        p.scripts = DummyRunner([ScriptStripComments(), *extra_scripts])
        p.sample = fake_sample
        p.setup_conds = lambda: None
        p.init = lambda all_prompts, all_seeds, all_subseeds: None

        with mock.patch.dict(shared.prompt_styles.styles, {"TestStyle": test_style}), \
                mock.patch.object(shared.opts, "data", {**shared.opts.data, "enable_prompt_comments_def": enable_comments, "save_images_before_face_restoration": False, "live_previews_enable": False}), \
                mock.patch.object(sd_models.model_data, "sd_model", sd_model), \
                mock.patch.object(sd_models, "reload_model_weights", lambda *a, **kw: sd_model), \
                mock.patch.object(torch_compile, "reconcile", lambda *a, **kw: None), \
                mock.patch.object(torch_compile, "new_batch", lambda *a, **kw: None), \
                mock.patch.object(sd_unet, "apply_unet", lambda: None), \
                mock.patch.object(extra_networks, "activate", lambda *a, **kw: None), \
                mock.patch.object(processing, "apply_circular_forge", lambda *a, **kw: None), \
                mock.patch.object(processing, "decode_latent_batch", lambda m, s, **kw: [torch.zeros((3, 64, 64)) for _ in range(s.shape[0])]), \
                mock.patch.object(shared_items, "get_sd_vae_model_name", lambda: None, create=True), \
                mock.patch.object(sampling_link, "generation", lambda *a, **kw: contextlib.nullcontext()), \
                mock.patch.object(images, "save_image", lambda *a, **kw: None):
            with contextlib.redirect_stdout(io.StringIO()):
                res = processing.process_images_inner(p)
        return res, p, sampled_prompts, prompt_batches_after

    prompt_c = "1girl\n/* block note */\nportrait # inline note"
    neg_c = "bad hands\n# neg note"

    res_save, _, sampled_save, _ = run_case(prompt_c, neg_c, enable_comments=True)
    info_save = res_save.infotexts[0]
    checks["Save comments True keeps applied styles and comments in infotext while stripping comments from sampling"] = (
        "masterwork" in info_save
        and "# inline note" in info_save
        and "/* block note */" in info_save
        and "Negative prompt: lowres, bad hands\n# neg note" in info_save
        and "# inline note" not in sampled_save[0][0][0]
        and "masterwork" in sampled_save[0][0][0]
    )

    res_nosave, _, _, _ = run_case(prompt_c, neg_c, enable_comments=False)
    info_nosave = res_nosave.infotexts[0]
    checks["Save comments False strips comments from infotext while preserving applied styles"] = (
        "masterwork" in info_nosave
        and "# inline note" not in info_nosave
        and "/* block note */" not in info_nosave
        and "Negative prompt: lowres, bad hands" in info_nosave
        and "# neg note" not in info_nosave
    )

    prompts_2x2 = ["alpha # c0", "beta # c1", "gamma # c2", "delta # c3"]
    negs_2x2 = ["n0 # nc0", "n1 # nc1", "n2 # nc2", "n3 # nc3"]
    res_batch, p_batch, _, _ = run_case(prompts_2x2, negs_2x2, enable_comments=True, n_iter=2, batch_size=2)
    checks["n_iter=2 batch_size=2 preserves distinct batch prompts with styles and comments without mutating p.prompts"] = (
        len(res_batch.infotexts) == 4
        and all(f"masterwork, {word} # c{idx}" in res_batch.infotexts[idx] for idx, word in enumerate(("alpha", "beta", "gamma", "delta")))
        and all(f"Negative prompt: lowres, n{idx} # nc{idx}" in res_batch.infotexts[idx] for idx in range(4))
        and all("#" not in x for x in p_batch.prompts)
    )

    res_dyn, _, _, _ = run_case(["orig # comment", "orig2 # comment2"], ["neg # c", "neg2 # c2"], enable_comments=True, n_iter=2, batch_size=1, extra_scripts=[DynamicPromptsScript()])
    checks["Dynamic Prompts rewriting p.all_prompts after ScriptStripComments is preserved in infotext"] = (
        res_dyn.infotexts[0].startswith("dyn_pos_0\nNegative prompt: dyn_neg_0\n")
        and res_dyn.infotexts[1].startswith("dyn_pos_1\nNegative prompt: dyn_neg_1\n")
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
        checks = comments_infotext_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_comments_infotext():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
