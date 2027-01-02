import importlib.util
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, *rel_parts):
    path = os.path.join(ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def assert_raises_assertion(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except AssertionError:
        return True
    return False


def run_checks():
    from modules import processing, sd_samplers, sd_schedulers

    checks = {}
    pff = load_module("prompts_from_file_tested", "scripts", "prompts_from_file.py")

    # 1. process_boolean_tag
    bool_ok = (
        all(pff.process_boolean_tag(v) is True for v in ("true", "True", "TRUE", "1", "yes", "Yes", "on", " ON "))
        and all(pff.process_boolean_tag(v) is False for v in ("false", "False", "FALSE", "0", "no", "No", "off", " OFF "))
        and assert_raises_assertion(pff.process_boolean_tag, "maybe")
        and assert_raises_assertion(pff.process_boolean_tag, "")
    )
    checks["process_boolean_tag accepts true/1/yes/on vs false/0/no/off and rejects invalid"] = bool_ok

    # 2. process_styles_tag
    checks["process_styles_tag splits comma-separated styles into clean list"] = (
        pff.process_styles_tag("Anime, Cinematic") == ["Anime", "Cinematic"]
        and pff.process_styles_tag(" single ") == ["single"]
        and pff.process_styles_tag("a, , b,") == ["a", "b"]
        and pff.process_styles_tag("") == []
    )

    # 3. process_sampler_tag
    alias_sampler = next((s for s in sd_samplers.all_samplers if s.aliases), None)
    alias_ok = True
    if alias_sampler is not None:
        alias_ok = pff.process_sampler_tag(alias_sampler.aliases[0].upper()) == alias_sampler.name
    checks["process_sampler_tag resolves canonical names/aliases and asserts on unknown"] = (
        pff.process_sampler_tag("euler a") == "Euler a"
        and pff.process_sampler_tag("Euler a") == "Euler a"
        and alias_ok
        and assert_raises_assertion(pff.process_sampler_tag, "nonexistent_sampler_xyz")
        and assert_raises_assertion(pff.process_sampler_tag, "")
    )

    # 4. process_scheduler_tag
    checks["process_scheduler_tag resolves labels, names, and aliases case-insensitively"] = (
        pff.process_scheduler_tag("karras") == "Karras"
        and pff.process_scheduler_tag("Karras") == "Karras"
        and pff.process_scheduler_tag("sgm_uniform") == "SGM Uniform"
        and pff.process_scheduler_tag("sgmuniform") == "SGM Uniform"
        and pff.process_scheduler_tag("SGMUniform") == "SGM Uniform"
        and pff.process_scheduler_tag("align_your_steps_gits") == "Align Your Steps GITS"
        and assert_raises_assertion(pff.process_scheduler_tag, "nonexistent_scheduler_xyz")
    )

    # Also test fallback to schedulers_map if a test adds an entry only there
    custom_sched = sd_schedulers.Scheduler("custom_sched", "Custom Sched", None)
    sd_schedulers.schedulers_map["CustomAliasKey"] = custom_sched
    try:
        map_fallback_ok = pff.process_scheduler_tag("customaliaskey") == "Custom Sched"
    finally:
        sd_schedulers.schedulers_map.pop("CustomAliasKey", None)
    checks["process_scheduler_tag falls back to sd_schedulers.schedulers_map case-insensitively"] = map_fallback_ok

    # 5. cmdargs canonical fields & #466 aliases
    canon_args = pff.cmdargs(
        '--prompt "a cat" --styles "Anime, Vivid" --sampler_name "euler a" '
        '--scheduler karras --enable_hr true --hr_upscaler "Latent" '
        '--hr_second_pass_steps 12 --denoising_strength 0.55 --hr_scale 1.75 '
        '--hr_resize_x 1024 --hr_resize_y 1536 --hr_cfg 6.5 '
        '--hr_sampler_name "dpm++ 2m" --hr_scheduler sgm_uniform'
    )
    canon_expected = {
        "prompt": "a cat",
        "styles": ["Anime", "Vivid"],
        "sampler_name": "Euler a",
        "scheduler": "Karras",
        "enable_hr": True,
        "hr_upscaler": "Latent",
        "hr_second_pass_steps": 12,
        "denoising_strength": 0.55,
        "hr_scale": 1.75,
        "hr_resize_x": 1024,
        "hr_resize_y": 1536,
        "hr_cfg": 6.5,
        "hr_sampler_name": "DPM++ 2M",
        "hr_scheduler": "SGM Uniform",
    }
    checks["cmdargs parses all canonical #466 fields accurately"] = (canon_args == canon_expected)

    alias_args = pff.cmdargs(
        '--hires_fix ON --upscaler "Latent (bicubic)" --hires_steps 15 '
        '--upscale_by 2.0 --resize_width_to 1280 --resize_height_to 1440 '
        '--hires_cfg_scale 5.5 --schedule_type SGMUniform --hr_schedule_type exponential'
    )
    alias_expected = {
        "enable_hr": True,
        "hr_upscaler": "Latent (bicubic)",
        "hr_second_pass_steps": 15,
        "hr_scale": 2.0,
        "hr_resize_x": 1280,
        "hr_resize_y": 1440,
        "hr_cfg": 5.5,
        "scheduler": "SGM Uniform",
        "hr_scheduler": "Exponential",
    }
    checks["cmdargs maps all readable #466 aliases to canonical attribute names"] = (alias_args == alias_expected)

    same_hr_args = pff.cmdargs('--hr_sampler_name "Use same sampler" --hr_scheduler "Use same scheduler"')
    checks["hr_sampler_name and hr_scheduler accept UI 'Use same ...' values as None"] = (
        same_hr_args == {"hr_sampler_name": None, "hr_scheduler": None}
        and assert_raises_assertion(pff.cmdargs, "--hr_sampler_name unknown_sampler")
        and assert_raises_assertion(pff.cmdargs, "--hr_scheduler unknown_scheduler")
    )

    # Verify all mapped attributes exist on real processing classes
    txt_p = processing.StableDiffusionProcessingTxt2Img(prompt="base")
    img_p = processing.StableDiffusionProcessingImg2Img(prompt="base")
    txt_attrs_ok = all(hasattr(txt_p, k) for k in (
        "styles", "sampler_name", "scheduler", "enable_hr", "hr_upscaler",
        "hr_second_pass_steps", "denoising_strength", "hr_scale",
        "hr_resize_x", "hr_resize_y", "hr_cfg", "hr_sampler_name", "hr_scheduler",
    ))
    img_attrs_ok = hasattr(img_p, "denoising_strength") and hasattr(img_p, "scheduler") and hasattr(img_p, "styles")
    checks["all canonical fields match StableDiffusionProcessingTxt2Img/Img2Img attributes"] = (
        txt_attrs_ok and img_attrs_ok
    )

    checks["prompt lines accept seed labels and numeric variation seeds"] = (
        pff.cmdargs('--seed "Rinkah 2027" --subseed 012') == {"seed": "Rinkah 2027", "subseed": 12}
    )

    # 6. Script.run() isolation & behavior
    script = pff.Script()
    captured = []

    def fake_process_images(cp):
        seen_overrides.append(dict(cp.override_settings))
        captured.append(cp)
        # Simulate process_images mutating cp.override_settings as real processing.py does
        cp.override_settings.pop("sd_model_checkpoint", None)
        return processing.Processed(cp, [], seed=cp.seed, all_prompts=[cp.prompt], infotexts=["info"])

    p_run = processing.StableDiffusionProcessingTxt2Img(
        prompt="base",
        seed=100,
        batch_size=2,
        n_iter=1,
        enable_hr=False,
        override_settings={"CLIP_stop_at_last_layers": 2},
        styles=["BaseStyle"],
    )
    prompt_lines = "\n".join([
        '--prompt "line1" --sd_model modelA --styles "Anime, Cinematic" --hires_fix true --upscale_by 1.5 --schedule_type karras',
        '--prompt "line2" --upscaler "Latent" --denoising_strength 0.45',
    ])

    seen_overrides = []
    fake_ckpt = types.SimpleNamespace(name="modelA.safetensors")
    with mock.patch.object(pff, "process_images", side_effect=fake_process_images), \
         mock.patch.object(pff.sd_models, "get_closet_checkpoint_match", return_value=fake_ckpt):
        script.run(p_run, True, False, "start", prompt_lines)

    line1_p, line2_p = captured
    checks["Script.run isolates override_settings and styles per line and advances seed"] = (
        len(captured) == 2
        and seen_overrides[0] == {"CLIP_stop_at_last_layers": 2, "sd_model_checkpoint": "modelA.safetensors"}
        and seen_overrides[1] == {"CLIP_stop_at_last_layers": 2}
        and p_run.override_settings == {"CLIP_stop_at_last_layers": 2}
        and line1_p.styles == ["Anime", "Cinematic"]
        and line2_p.styles == ["BaseStyle"]
        and p_run.styles == ["BaseStyle"]
        and line1_p.enable_hr is True
        and line1_p.hr_scale == 1.5
        and line1_p.scheduler == "Karras"
        and line2_p.enable_hr is False
        and line2_p.hr_upscaler == "Latent"
        and line2_p.denoising_strength == 0.45
        and line1_p.seed == 100
        and line2_p.seed == 102
        and p_run.seed == 104
    )

    # 7. Img2Img denoising_strength + explicit enable_hr=False on a previously enabled txt2img p
    img_captured = []

    def fake_process_img2img(cp):
        img_captured.append(cp)
        return processing.Processed(cp, [], seed=cp.seed, all_prompts=[cp.prompt], infotexts=["info"])

    p_img = processing.StableDiffusionProcessingImg2Img(prompt="base", seed=42, denoising_strength=0.75)
    p_hr_on = processing.StableDiffusionProcessingTxt2Img(prompt="base", seed=42, enable_hr=True)
    with mock.patch.object(pff, "process_images", side_effect=fake_process_img2img):
        script.run(p_img, False, False, "start", '--prompt "i2i" --denoising_strength 0.35 --schedule_type exponential')
        script.run(p_hr_on, False, False, "start", '--prompt "hr_off" --enable_hr false')
    checks["Script.run handles img2img denoising_strength and explicit enable_hr=false"] = (
        len(img_captured) == 2
        and img_captured[0].denoising_strength == 0.35
        and img_captured[0].scheduler == "Exponential"
        and not hasattr(img_captured[0], "enable_hr")
        and img_captured[1].enable_hr is False
        and p_hr_on.enable_hr is True
    )

    # 8. Invalid commandline falls back to plain prompt cleanly via errors.report
    fallback_captured = []

    def fake_fallback(cp):
        fallback_captured.append(cp)
        return processing.Processed(cp, [], seed=cp.seed, all_prompts=[cp.prompt], infotexts=["info"])

    p_bad = processing.StableDiffusionProcessingTxt2Img(prompt="", seed=1)
    with mock.patch.object(pff, "process_images", side_effect=fake_fallback), \
         mock.patch.object(pff.errors, "report") as mock_report:
        script.run(p_bad, False, False, "start", "--prompt hello --scheduler bad_scheduler")
    checks["Script.run reports error and falls back to raw prompt on invalid option value"] = (
        mock_report.call_count == 1
        and len(fallback_captured) == 1
        and fallback_captured[0].prompt == "--prompt hello --scheduler bad_scheduler"
    )

    # 9. Extra tags: sd_vae, filename_pattern, clip_skip, hr_prompt, hr_negative_prompt, shift, hr_shift + hires job/tqdm count
    fake_vaes = {"sdxl_vae.safetensors": "/models/VAE/sdxl_vae.safetensors", "sub/qwen_image_vae.safetensors": "/models/VAE/sub/qwen_image_vae.safetensors"}
    with mock.patch.dict(pff.sd_vae.vae_dict, fake_vaes, clear=True), \
         mock.patch.object(pff.sd_vae, "find_vae", return_value=None):
        vae_ok = (
            pff.process_vae_tag("automatic") == "Automatic"
            and pff.process_vae_tag("auto") == "Automatic"
            and pff.process_vae_tag("none") == "None"
            and pff.process_vae_tag("sdxl_vae.safetensors") == "sdxl_vae.safetensors"
            and pff.process_vae_tag("SDXL_VAE") == "sdxl_vae.safetensors"
            and pff.process_vae_tag("qwen_image_vae") == "sub/qwen_image_vae.safetensors"
            and assert_raises_assertion(pff.process_vae_tag, "missing_vae_xyz")
            and assert_raises_assertion(pff.process_vae_tag, "   ")
        )
        extra_args = pff.cmdargs(
            '--prompt "base cat" --sd_vae SDXL_VAE --filename_pattern "[seed]-[model_name]" '
            '--clip_skip 2 --shift 3.5 --hr_shift 2.25 --hr_prompt detailed fur sharp eyes '
            '--hr_negative_prompt blurry artifacts --enable_hr true --steps 20 --hr_second_pass_steps 10'
        )
    checks["cmdargs parses sd_vae, filename_pattern, clip_skip, shift, hr_shift, hr_prompt, hr_negative_prompt"] = (
        vae_ok
        and extra_args["sd_vae"] == "sdxl_vae.safetensors"
        and extra_args["filename_pattern"] == "[seed]-[model_name]"
        and extra_args["clip_skip"] == 2
        and extra_args["shift"] == 3.5
        and extra_args["hr_shift"] == 2.25
        and extra_args["hr_prompt"] == "detailed fur sharp eyes"
        and extra_args["hr_negative_prompt"] == "blurry artifacts"
    )

    extra_captured = []
    extra_overrides = []
    tqdm_totals = []

    def fake_extra_process(cp):
        extra_captured.append(cp)
        extra_overrides.append(dict(cp.override_settings))
        return processing.Processed(cp, [], seed=cp.seed, all_prompts=[cp.prompt], infotexts=["info"])

    fake_tqdm = types.SimpleNamespace(updateTotal=lambda total: tqdm_totals.append(total))
    p_extra = processing.StableDiffusionProcessingTxt2Img(prompt="", seed=7, steps=20, n_iter=1, enable_hr=False)
    p_i2i_strip = processing.StableDiffusionProcessingImg2Img(prompt="", seed=7, steps=20, n_iter=1)
    extra_lines = "\n".join([
        '--prompt "line1" --sd_vae SDXL_VAE --filename_pattern "[seed]" --clip_skip 3 --shift 3.0 --hr_shift 1.5 --hr_prompt hi --hr_negative_prompt lo --enable_hr true --steps 20 --hr_second_pass_steps 8',
        '--prompt "line2" --steps 12',
    ])
    orig_refined = pff.state.processing_has_refined_job_count
    orig_job_count = pff.state.job_count
    try:
        pff.state.processing_has_refined_job_count = False
        with mock.patch.dict(pff.sd_vae.vae_dict, fake_vaes, clear=True), \
             mock.patch.object(pff, "process_images", side_effect=fake_extra_process), \
             mock.patch.object(pff.shared, "total_tqdm", fake_tqdm):
            script.run(p_extra, False, False, "start", extra_lines)
            hr_job_count = pff.state.job_count
            hr_refined = pff.state.processing_has_refined_job_count
            script.run(p_i2i_strip, False, False, "start", '--prompt "i2i" --enable_hr true --hr_shift 2.0 --shift 4.0')
    finally:
        pff.state.processing_has_refined_job_count = orig_refined
        pff.state.job_count = orig_job_count

    checks["Script.run applies new override/hr tags, updates hires tqdm/job_count, and strips hr_* on img2img"] = (
        len(extra_captured) == 3
        and extra_overrides[0] == {"sd_vae": "sdxl_vae.safetensors", "samples_filename_pattern": "[seed]", "CLIP_stop_at_last_layers": 3}
        and extra_overrides[1] == {}
        and extra_captured[0].shift == 3.0
        and extra_captured[0].hr_shift == 1.5
        and extra_captured[0].hr_prompt == "hi"
        and extra_captured[0].hr_negative_prompt == "lo"
        and hr_job_count == 3
        and hr_refined is True
        and tqdm_totals == [20 + 8 + 12]
        and extra_captured[2].shift == 4.0
        and not hasattr(extra_captured[2], "enable_hr")
        and not hasattr(extra_captured[2], "hr_shift")
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        from modules import processing  # noqa: F401
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_prompts_from_file():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
