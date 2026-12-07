import importlib
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stub(name):
    import comfy.supported_models
    from modules_forge import families

    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    return types.SimpleNamespace(family=families.describe(by_name[name]), sd_checkpoint_info=types.SimpleNamespace(title=f"{name}.safetensors [0] [{name}]", filename=f"/models/{name}.safetensors"),
                                 forge_objects_original=types.SimpleNamespace(unet=types.SimpleNamespace(get_model_object=lambda key: None)))


def family_checks(checks):
    import gradio as gr
    from modules import scripts, sd_models
    from modules_forge import family_controls

    txt2img = scripts.scripts_txt2img.script("Family").family
    kinds = [type(x).__name__ for x in txt2img.inputs]
    checks["Family script: the default sections give the inputs of before, in their order"] = kinds == ["Dropdown", "Slider", "Checkbox", "Number", "Number", "Image", "Image", "Dropdown", "Slider", "Number", "Textbox", "Image", "Image", "Image"]
    checks["Family script: the default sections give the paste fields of before"] = [x.api for x in txt2img.paste_fields] == ["variant", "shift", "frames", "fps", "video_upscaler", "video_upscale_by", "duration", "lyrics"]

    made = {}
    with gr.Blocks():
        for tabname, sections, allowed in (("video", ("family", "video"), family_controls.VIDEO_KINDS), ("audio", ("family", "audio"), ("audio",))):
            controls = family_controls.create(lambda x, t=tabname: f"test_{t}_{x}", sections)
            width = gr.Slider(elem_id=f"test_{tabname}_width") if tabname == "video" else None
            height = gr.Slider(elem_id=f"test_{tabname}_height") if tabname == "video" else None
            sampler, scheduler = gr.Dropdown(choices=["Euler"], value="Euler"), gr.Dropdown(choices=["Automatic"], value="Automatic")
            steps, cfg, negative = gr.Slider(), gr.Slider(), gr.Textbox()
            family_controls.bind_controls(f"test_{tabname}", controls, width, height, sampler, scheduler, steps, cfg, negative, kinds=allowed)
            made[tabname] = family_controls.tabs[f"test_{tabname}"]
    video, audio = made["video"].controls, made["audio"].controls
    checks["family controls: a tab with some sections has only those, the paste fields of its own"] = (
        video.audio is None and video.references is None and video.enhancer is None and video.frames is not None and audio.video is None and audio.frames is None
        and audio.audio_duration is not None and [x.api for x in audio.paste_fields] == ["variant", "shift", "duration", "lyrics"])
    found = family_controls.outputs()
    checks["family controls: outputs leave out the sections and the size a tab does not have"] = (
        not any(x is None for x in found) and any(x is video.frames for x in found) and any(x is audio.audio for x in found) and any(x is made["video"].width for x in found))

    values = [None] * len(family_controls.watched)
    states = {}
    for name in ("MiniMaxH3", "StableAudio3", "Anima"):
        sd_models.model_data.sd_model = stub(name)
        out = family_controls.refresh(None, *values)
        states[name] = {
            "txt2img": (out[txt2img.video]["visible"], out[txt2img.audio]["visible"], out[txt2img.defaults]["visible"]),
            "video": (out[video.video]["visible"], out[video.defaults]["visible"], out[made["video"].width]["visible"], out[video.frames].get("value")),
            "audio": (out[audio.audio]["visible"], out[audio.defaults]["visible"]),
        }
    sd_models.model_data.sd_model = None
    checks["refresh: a video family shows its Video controls in the Video tab and nothing in the Audio tab, txt2img as before"] = states["MiniMaxH3"] == {
        "txt2img": (True, False, True), "video": (True, True, True, 124), "audio": (False, False)}
    checks["refresh: an audio family shows its Audio controls in the Audio tab and nothing in the Video tab, txt2img as before"] = states["StableAudio3"] == {
        "txt2img": (False, True, True), "video": (False, False, True, None), "audio": (True, True)}
    checks["refresh: an image family shows nothing in the Video and Audio tabs"] = states["Anima"] == {
        "txt2img": (False, False, True), "video": (False, False, True, None), "audio": (False, False)}
    for tabname in ("test_video", "test_audio"):
        family_controls.tabs.pop(tabname)


def runner_checks(checks, demo):
    import gradio as gr
    from modules import scripts, shared, shared_items
    # loaded with the ControlNet scripts, whose folder is on sys.path only while they load
    ControlNetUiGroup = sys.modules["lib_controlnet.controlnet_ui.controlnet_ui_group"].ControlNetUiGroup

    class Marked(scripts.Script):
        media_tabs = ("audio",)

        def title(self):
            return "Sampler"

    class Plain(scripts.Script):
        def title(self):
            return "Some extension"

    class Prompts(scripts.Script):
        def title(self):
            return "Dynamic Prompts v2.17.1"

    shown = {cls.__name__: [scripts.shows_in_tab(cls(), tab) for tab in ("txt2img", "img2img", "video", "audio")] for cls in (Marked, Plain, Prompts)}
    checks["criterion: media_tabs wins over the table, a script in neither shows only in txt2img and img2img, the table matches by title pattern"] = shown == {
        "Marked": [True, True, False, True], "Plain": [True, True, False, False], "Prompts": [True, True, True, True]}

    classic = [g for g in ControlNetUiGroup.all_ui_groups if not g.media]
    unit_count = shared.opts.data.get("control_net_unit_count", 3)
    checks["ControlNet: the txt2img and img2img units register their callbacks as before"] = len(classic) == 2 * unit_count and all(g.callbacks_registered for g in classic)

    ids = {}
    for block in demo.blocks.values():
        elem_id = getattr(block, "elem_id", None)
        if elem_id:
            ids[elem_id] = ids.get(elem_id, 0) + 1
    built = {}
    for tabname in scripts.MEDIA_TABS:
        runner = getattr(scripts, f"scripts_{tabname}")
        empty = not runner.scripts
        runner.initialize_scripts(False, tabname=tabname)
        scripts.scripts_current = runner
        try:
            with gr.Blocks() as blocks:
                gr.Button(elem_id=f"{tabname}_generate")
                if tabname == "video":
                    gr.Slider(elem_id=f"{tabname}_width")
                    gr.Slider(elem_id=f"{tabname}_height")
                runner.prepare_ui()
                for category in shared_items.ui_reorder_categories():
                    if category == "scripts":
                        runner.setup_ui()
                    else:
                        runner.setup_ui_for_section(category)
        finally:
            scripts.scripts_current = None
        built[tabname] = (empty, runner, blocks)

    titles = {tab: sorted(x.title() for x in runner.scripts) for tab, (empty, runner, blocks) in built.items()}
    checks["runners: scripts_video and scripts_audio start empty and take only the scripts of their tab"] = (
        all(empty for empty, runner, blocks in built.values()) and titles == {"video": ["Comments", "ControlNet", "Family", "Sampler", "Seed"], "audio": ["Comments", "Family", "Sampler", "Seed"]})
    checks["runners: the scripts of a media tab are txt2img-like with the tab as tabname"] = all(
        x.tabname == tab and x.is_txt2img and not x.is_img2img for tab, (empty, runner, blocks) in built.items() for x in runner.scripts)

    classic_dupes = {k for k, n in ids.items() if n > 1}
    clashes = {}
    for tabname, (empty, runner, blocks) in built.items():
        own = [getattr(b, "elem_id", None) for b in blocks.blocks.values() if getattr(b, "elem_id", None)]
        clashes[tabname] = sorted({x for x in own if x in ids and x not in classic_dupes and x not in (f"{tabname}_generate", f"{tabname}_width", f"{tabname}_height")})
    checks["runners: the element ids of a media tab do not take ids that are unique in txt2img and img2img"] = clashes == {"video": [], "audio": []}
    video = built["video"][1]
    checks["runners: built-in ids take the tab as prefix"] = (
        video.script("Sampler").steps.elem_id == "video_steps" and video.script("Seed").seed.elem_id == "video_seed" and video.script("Family").family.frames.elem_id == "video_family_frames")

    media = [g for g in ControlNetUiGroup.all_ui_groups if g.tabname == "video"]
    checks["ControlNet: the units of the Video tab take its generate button and size, and register their callbacks there"] = (
        len(media) == unit_count and all(g.callbacks_registered and g.submit_button.elem_id == "video_generate" and g.width_slider.elem_id == "video_width" for g in media)
        and not any(g.tabname == "audio" for g in ControlNetUiGroup.all_ui_groups))


def run_checks():
    from modules import scripts, ui

    checks = {}
    checks["runners: load_scripts makes scripts_video and scripts_audio"] = isinstance(scripts.scripts_video, scripts.ScriptRunner) and isinstance(scripts.scripts_audio, scripts.ScriptRunner)
    demo = ui.create_ui()
    family_checks(checks)
    runner_checks(checks, demo)

    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return sum(not ok for ok in checks.values())


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        importlib.import_module("modules.launch_utils")
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        from modules import initialize, sd_models
        # the scripts and extensions without loading a checkpoint
        sd_models.model_data.was_loaded_at_least_once = True
        initialize.initialize()
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_media_tabs():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
