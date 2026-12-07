import html
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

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
    from modules import scripts, shared, ui_media_tabs
    # loaded with the ControlNet scripts, whose folder is on sys.path only while they load
    ControlNetUiGroup = sys.modules["lib_controlnet.controlnet_ui.controlnet_ui_group"].ControlNetUiGroup

    made = {}

    def script_class(name, title, tabs=None):
        def __init__(self):
            made[name] = made.get(name, 0) + 1

        return type(name, (scripts.Script,), {"media_tabs": tabs, "__init__": __init__, "title": lambda self: title, "show": lambda self, is_img2img: scripts.AlwaysVisible})

    classes = [script_class("Marked", "Dynamic Prompts v2.17.1", ("audio",)), script_class("Plain", "Some extension"), script_class("Prompts", "Dynamic Prompts v2.17.1"),
               script_class("Named", "Comments"), script_class("Video", "Some extension", "video"), script_class("Broken", "Some extension", True)]
    txt2img = [cls() for cls in classes]
    made.clear()
    shown = {}
    data = [scripts.ScriptClassData(cls, f"{cls.__name__}.py", "", cls.__name__) for cls in classes]
    with mock.patch.object(scripts, "scripts_data", data), mock.patch.object(scripts.scripts_txt2img, "scripts", txt2img):
        for tab in scripts.MEDIA_TABS:
            runner = scripts.ScriptRunner()
            runner.initialize_scripts(False, tabname=tab)
            shown[tab] = sorted(type(x).__name__ for x in runner.scripts)
            copies = [x for x in runner.scripts if type(x).__name__ == "Prompts"]
            shown[f"{tab} copy"] = len(copies) == 1 and copies[0] is not txt2img[2] and copies[0].tabname == tab and txt2img[2].tabname is None
    checks["criterion: media_tabs wins over the table, a script in neither shows only in txt2img and img2img, the table matches by the title of the txt2img instance"] = shown == {
        "video": ["Prompts", "Video"], "video copy": True, "audio": ["Marked", "Prompts"], "audio copy": True}
    checks["criterion: a media tab runs __init__ only for the scripts with media_tabs that show in it, a table script is a copy of its txt2img instance"] = made == {"Video": 1, "Marked": 1}

    unit_count = shared.opts.data.get("control_net_unit_count", 3)
    classic = [g for g in ControlNetUiGroup.all_ui_groups if not g.media][:2 * unit_count]
    checks["ControlNet: the txt2img and img2img units register their callbacks as before"] = len(classic) == 2 * unit_count and all(g.callbacks_registered for g in classic)

    runners = {tab: getattr(scripts, f"scripts_{tab}") for tab in scripts.MEDIA_TABS}
    titles = {tab: sorted(x.title() for x in runner.scripts) for tab, runner in runners.items()}
    checks["runners: the built-in scripts of the media tabs mark themselves with media_tabs, the table is for extensions"] = (
        all(x.media_tabs is not None for runner in runners.values() for x in runner.scripts) and set(scripts.MEDIA_SCRIPTS) == {"dynamic prompts v*"})
    checks["runners: scripts_video and scripts_audio take only the scripts of their tab"] = titles == {
        "video": ["Comments", "ControlNet", "Family", "Sampler", "Seed"], "audio": ["Comments", "Family", "Sampler", "Seed"]}
    checks["runners: the scripts of a media tab are txt2img-like with the tab as tabname"] = all(
        x.tabname == tab and x.is_txt2img and not x.is_img2img for tab, runner in runners.items() for x in runner.scripts)

    media_blocks = {key for tab in scripts.MEDIA_TABS for key in ui_media_tabs.tabs[tab].interface.blocks}
    rest = {}
    for key, block in demo.blocks.items():
        if key not in media_blocks and getattr(block, "elem_id", None):
            rest[block.elem_id] = rest.get(block.elem_id, 0) + 1
    clashes = {tab: sorted({b.elem_id for b in ui_media_tabs.tabs[tab].interface.blocks.values() if getattr(b, "elem_id", None) and rest.get(b.elem_id) == 1}) for tab in scripts.MEDIA_TABS}
    checks["runners: the element ids of a media tab do not take ids that are unique in the rest of the UI"] = clashes == {"video": [], "audio": []}
    video = runners["video"]
    checks["runners: built-in ids take the tab as prefix"] = (
        video.script("Sampler").steps.elem_id == "video_steps" and video.script("Seed").seed.elem_id == "video_seed" and video.script("Family").family.frames.elem_id == "video_family_frames")

    media = [g for g in ControlNetUiGroup.all_ui_groups if g.tabname == "video"]
    checks["ControlNet: the units of the Video tab take its generate button and size, and register their callbacks there"] = (
        len(media) == unit_count and all(g.callbacks_registered and g.submit_button.elem_id == "video_generate" and g.width_slider.elem_id == "video_width" for g in media)
        and not any(g.tabname == "audio" for g in ControlNetUiGroup.all_ui_groups))


def ui_checks(checks, demo):
    import gradio as gr
    from modules import infotext_utils, scripts, shared, ui_media_tabs

    checks["tabs: Video and Audio right after img2img, with ids video and audio"] = shared.tab_names[:5] == [infotext_utils.tab_labels.get("txt2img", "txt2img"), "img2img", "Video", "Audio", "Extras"]
    config = demo.get_config_file()
    ids = {c["id"] for c in config["components"]}
    missing = [cid for dep in config["dependencies"] for cid in dep.get("inputs", []) + dep.get("outputs", []) if cid not in ids]
    elems = {c.get("props", {}).get("elem_id") for c in config["components"]}
    checks["tabs: every event of the UI points to components that exist, the tabs have their toprow, outputs and Extra Networks"] = not missing and {
        f"{tab}_{x}" for tab in ("video", "audio") for x in ("generate", "prompt", "gallery", "video", "audio", "extra_tabs", "steps", "seed", "cfg_scale", "batch_count")} <= elems and {"tab_video", "tab_audio"} <= elems
    checks["tabs: the Video tab has a size, the Audio tab a batch size and no size"] = {"video_width", "video_height", "audio_batch_size"} <= elems and not {"audio_width", "audio_height", "video_batch_size"} & elems
    checks["tabs: no send to buttons under the outputs of the media tabs"] = not any(x and x.startswith(("video_send_to", "audio_send_to")) for x in elems)

    video, audio = (scripts.scripts_video.script("Family").family, scripts.scripts_audio.script("Family").family)
    checks["Family in the Video tab: Family and Video only, first and last frame as files of bytes, Upscale by 1 to 8 as the API"] = (
        video.audio is None and video.references is None and isinstance(video.first_frame, gr.File) and video.first_frame.type == "binary" and video.upscale_by.maximum == 8.0)
    checks["Family in the Audio tab: Family and Audio with the musical arguments of ACE-Step 1.5"] = (
        audio.video is None and audio.music is not None and [x for x in audio.names if x not in ("variant", "shift", "mu_by_resolution")] == ["audio_duration", "lyrics", "bpm", "timesignature", "language", "keyscale", "generate_audio_codes"])

    fields = {tab: [x.label for x in infotext_utils.paste_fields[tab]["fields"] if isinstance(x.label, str)] for tab in ("video", "audio")}
    checks["paste: the media tabs take Prompt, Steps, Seed and the fields of their kind from an infotext"] = (
        {"Prompt", "Negative prompt", "CFG scale", "Size-1", "Steps", "Seed", "Frames", "FPS"} <= set(fields["video"]) and {"Prompt", "Batch size", "Steps", "Seed", "Duration", "Lyrics"} <= set(fields["audio"])
        and infotext_utils.paste_fields["video"]["override_settings_component"] is not None)
    pasted = {x.component.elem_id: x.function({"Audio encode recipe": "ace15_encode", "Audio encode recipe arguments": '{"bpm": 90, "keyscale": "A minor"}'})
              for x in infotext_utils.paste_fields["audio"]["fields"] if x.function is not None and "family_" in (x.component.elem_id or "")}
    checks["paste: the ACE-Step 1.5 arguments of an infotext, the defaults for the ones it does not have"] = (
        pasted.get("audio_family_bpm") == 90 and pasted.get("audio_family_keyscale") == "A minor" and pasted.get("audio_family_timesignature") == "2" and pasted.get("audio_family_generate_audio_codes") is True)

    res = ui_media_tabs.restore_progress("task(none)")
    checks["restore progress: the fallback fills the video, audio, and download outputs"] = len(res) == 7 and "Couldn't restore progress" in res[-1]

    checks["model selector: Video and Audio tabs have filtered dropdown, refresh button, and mismatch banner"] = {
        f"{tab}_{suffix}" for tab in ("video", "audio") for suffix in ("model", "model_refresh", "model_banner")
    } <= elems

    model_ids = {tabs_obj.model_dropdown._id: tab for tab, tabs_obj in ui_media_tabs.tabs.items()}
    deps = config["dependencies"]
    model_deps = [dep for dep in deps if any(t[0] in model_ids for t in dep.get("targets", []))]
    tab_select_deps = [dep for dep in deps if any(c.get("props", {}).get("elem_id") in ("tab_video", "tab_audio") for c in config["components"] if c["id"] in [t[0] for t in dep.get("targets", [])])]
    checks["model selector: dropdowns bind only .input (never .change) and tab switches trigger zero loads"] = (
        len(model_deps) == 2
        and all(t[1] == "input" for dep in model_deps for t in dep["targets"])
        and tab_select_deps == []
    )


def generation_checks(checks):
    import base64
    import io
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image
    from modules import call_queue, processing, scripts, sd_models, shared, ui_media_tabs
    from modules.api import api
    from modules_forge import media

    seen = {}

    def fabricated(p):
        seen["p"] = p
        return processing.Processed(p, [Image.new("RGB", (64, 48))], seed=1, info="x", infotexts=["x"], media=seen.get("media", []))

    app = FastAPI()
    api.Api(app, call_queue.queue_lock)
    client = TestClient(app)
    originals = api.process_images, processing.process_images
    api.process_images = processing.process_images = fabricated
    buffer = io.BytesIO()
    Image.new("RGB", (40, 24), (200, 30, 90)).save(buffer, format="PNG")
    png = buffer.getvalue()
    request = types.SimpleNamespace(username=None)

    def tab_p(tab, values):
        state = ui_media_tabs.tabs[tab]
        runner = state.runner
        given = {x: x.value for x in state.inputs[1:]}
        named = dict(zip(state.names, state.inputs[1:]))
        family = runner.script("Family").family
        sampler, seed = runner.script("Sampler"), runner.script("Seed")
        where = {"steps": sampler.steps, "sampler_name": sampler.sampler_name, "scheduler": sampler.scheduler, "seed": seed.seed, **named,
                 **{name: x for name, x in zip(family.names, family.inputs)}}
        for key, value in values.items():
            given[where[key]] = value
        # the index the Script list gives after its preprocess, None is 0
        given[runner.inputs[0]] = 0
        seen.pop("p", None)
        out = ui_media_tabs.generate_function(tab, "task(test)", request, *[given[x] for x in state.inputs[1:]])
        return seen.get("p"), out

    def differ(tab, ref):
        found = [x for x in fields if tab is None or ref is None or getattr(tab, x) != getattr(ref, x)]
        for x in found:
            print(f"differs: {x}: tab {getattr(tab, x, None)!r:.120} api {getattr(ref, x, None)!r:.120}")
        return found

    def api_p(payload):
        seen.pop("p", None)
        status = client.post("/sdapi/v1/txt2img", json=payload).status_code
        return seen.get("p"), status

    # denoising_strength is left out: without hires fix it does nothing, the API has the None of StableDiffusionProcessing and txt2img its slider
    fields = ("prompt", "negative_prompt", "styles", "seed", "subseed", "subseed_strength", "seed_resize_from_h", "seed_resize_from_w", "sampler_name", "scheduler", "steps", "cfg_scale",
              "width", "height", "n_iter", "batch_size", "enable_hr", "variant", "shift", "mu_by_resolution", "frames", "fps", "first_frame", "last_frame",
              "reference_images", "reference_videos", "reference_audios", "video_upscaler", "video_upscale_by", "duration", "lyrics", "recipes", "override_settings", "stage_sigmas", "camera_pose")
    common = {"prompt": "a cat on a boat", "negative_prompt": "blurry", "steps": 9, "sampler_name": "Euler", "scheduler": "Karras", "cfg_scale": 1.5, "seed": 1234, "n_iter": 2}
    try:
        sd_models.model_data.sd_model = stub("MiniMaxH3")
        tab, out = tab_p("video", dict(common, width=320, height=192, frames=41, fps=12.5, first_frame=png, upscaler="Lanczos", upscale_by=1.5))
        ref, status = api_p(dict(common, width=320, height=192, frames=41, fps=12.5, first_frame=base64.b64encode(png).decode(), video_upscaler="Lanczos", video_upscale_by=1.5))
        diff = differ(tab, ref)
        checks["parity: a video request from the Video tab builds the p of the same request to /sdapi/v1/txt2img"] = status == 200 and tab is not None and diff == []
        checks["parity: the first frame reaches p as the bytes of the file, as from the API"] = tab is not None and tab.first_frame == png and tab.scripts is scripts.scripts_video and not tab.is_api

        sd_models.model_data.sd_model = stub("ACEStep15")
        music = {"bpm": 96, "timesignature": "4", "language": "es", "keyscale": "A minor", "generate_audio_codes": False}
        tab, out = tab_p("audio", dict(common, batch_size=2, audio_duration=12.5, lyrics="la la\nla", **music))
        ref, status = api_p(dict(common, batch_size=2, duration=12.5, lyrics="la la\nla", recipes={"ace15_encode": music}))
        diff = differ(tab, ref)
        checks["parity: an audio request with the ACE-Step 1.5 arguments from the Audio tab builds the p of the same request to /sdapi/v1/txt2img"] = status == 200 and tab is not None and diff == []
        tab, out = tab_p("audio", dict(common, audio_duration=0, lyrics=""))
        checks["parity: the ACE-Step 1.5 arguments at their defaults leave recipes empty, 0 leaves the duration to the family"] = tab is not None and tab.recipes is None and tab.duration is None

        for name in ("MiniMaxH3", "Anima"):
            sd_models.checkpoint_aliases[f"test_{name}"] = types.SimpleNamespace(title=f"{name}.safetensors [0]", name_for_extra=name, filename=f"/models/{name}.safetensors", family=stub(name).family)
        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "test_Anima", "disable_weights_auto_swap": False}), mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", True):
            sd_models.model_data.sd_model = stub("Anima")
            tab, out = tab_p("video", dict(common, frames=41, fps=12.5, first_frame=png, override_settings=["Model hash: test_MiniMaxH3"]))
            ref, status = api_p(dict(common, frames=41, fps=12.5, first_frame=base64.b64encode(png).decode(), override_settings={"sd_model_checkpoint": "test_MiniMaxH3"}))
            checks["checkpoint: with an image model loaded, an override to a video checkpoint runs in the Video tab with the p of the same request to the API"] = (
                status == 200 and tab is not None and differ(tab, ref) == [] and tab.frames == 41)
            sd_models.model_data.sd_model = None
            shared.opts.data["sd_model_checkpoint"] = "test_MiniMaxH3"
            tab, out = tab_p("video", dict(common, frames=41, fps=12.5))
            ref, status = api_p(dict(common, frames=41, fps=12.5))
            checks["checkpoint: with no model loaded (--skip-load-model-at-start), the video checkpoint of the settings runs in the Video tab as from the API"] = (
                status == 200 and tab is not None and differ(tab, ref) == [] and tab.frames == 41)

            sd_models.model_data.sd_model = stub("MiniMaxH3")
            runs, _ = tab_p("video", dict(common, variant="fl2va"))
            made, out = tab_p("video", dict(common, variant="ref2va"))
            references = out[-1] if made is None else ""
            made, out = tab_p("video", dict(common, variant="distilled"))
            detail = client.post("/sdapi/v1/txt2img", json=dict(common, variant="distilled")).json().get("detail") or "?"
            checks["variant: the Video tab refuses a variant that takes reference images, and one of another family with the message of the API"] = (
                runs is not None and runs.variant == "fl2va" and "has no reference images, and the ref2va variant of" in references and made is None and html.escape(detail) in out[-1])
        for name in ("MiniMaxH3", "Anima"):
            sd_models.checkpoint_aliases.pop(f"test_{name}")

        refused = {}
        for tab, name in (("video", "Anima"), ("video", "ACEStep15"), ("audio", "MiniMaxH3"), ("audio", "Anima")):
            sd_models.model_data.sd_model = stub(name)
            made, out = tab_p(tab, dict(common))
            refused[(tab, name)] = out[-1] if made is None and out[0] is None else None
        checks["kind: a tab refuses a model of another kind before it generates, with the tab that makes it, as a message and not an exception"] = (
            all(refused.values()) and "the Video tab" in refused[("audio", "MiniMaxH3")] and "the Audio tab" in refused[("video", "ACEStep15")]
            and refused[("video", "Anima")].startswith("<div class='error'>The Video tab makes video"))

        sd_models.model_data.sd_model = stub("MiniMaxH3")
        with tempfile.TemporaryDirectory() as media_dir:
            v1 = os.path.join(media_dir, "first.mp4")
            v2 = os.path.join(media_dir, "second.mp4")
            a1 = os.path.join(media_dir, "track.flac")
            for p_file in (v1, v2, a1):
                with open(p_file, "wb") as f:
                    f.write(b"media-" + os.path.basename(p_file).encode())

            media.latest.key = ("keep", ["keep"])
            media.latest.files = [("image", "keep.png")]

            seen["media"] = [media.MediaResult("av", None, 24.0, path=v1), media.MediaResult("av", None, 24.0, path=v2)]
            tab, out = tab_p("video", dict(common))
            seen.pop("media")
            checks["outputs: the video of this generation goes to the player, with download list and no global media.latest overwrite"] = (
                out[1].get("value") == v1
                and out[1].get("visible")
                and not out[2].get("visible")
                and out[3].get("value") == [v1, v2]
                and out[3].get("visible")
                and media.latest.key == ("keep", ["keep"])
                and media.latest.files == [("image", "keep.png")]
            )
            show = ui_media_tabs.selected_media("video")
            picked = [show(out[4], index)[0].get("value") for index in (1, 0, -1)]
            stale = show(json.dumps(dict(json.loads(out[4]), job_timestamp="0")), 1)[0]
            checks["outputs: the player follows the item selected in the gallery of a batch, and stays for another generation"] = picked == [v2, v1, v1] and "value" not in stale

            sd_models.model_data.sd_model = stub("ACEStep15")
            seen["media"] = [media.MediaResult("audio", None, None, path=a1)]
            _, out_audio = tab_p("audio", dict(common))
            seen.pop("media")
            checks["outputs: consecutive video and audio tabs keep separate per-tab latest media lists"] = (
                [p_file for _, p_file in ui_media_tabs.latest["video"][1]] == [v1, v2]
                and [p_file for _, p_file in ui_media_tabs.latest["audio"][1]] == [a1]
                and out_audio[3].get("value") == [a1]
            )

            save_dir = os.path.join(media_dir, "saved")
            with mock.patch.dict(shared.opts.data, {"outdir_save": save_dir, "save_selected_only": False}):
                dl_all, log_all = ui_media_tabs.save_media("video", out[4], False, 0)
                dl_dup, _ = ui_media_tabs.save_media("video", out[4], True, 0)
            with mock.patch.dict(shared.opts.data, {"outdir_save": save_dir, "save_selected_only": True}):
                dl_sel, _ = ui_media_tabs.save_media("video", out[4], False, 1)
            checks["outputs: save_media copies selected or all media without clobbering and builds zip when requested"] = (
                dl_all.get("visible")
                and len(dl_all.get("value", [])) == 2
                and all(os.path.isfile(p_file) for p_file in dl_all["value"])
                and os.path.basename(dl_all["value"][0]) == "first.mp4"
                and "first.mp4" in log_all
                and dl_dup.get("value")[0].endswith(".zip")
                and os.path.isfile(dl_dup["value"][0])
                and os.path.basename(dl_dup["value"][1]) == "first_1.mp4"
                and [os.path.basename(p_file) for p_file in dl_sel.get("value", [])] == ["second_2.mp4"]
            )

            sd_models.model_data.sd_model = stub("MiniMaxH3")
            with mock.patch.dict(shared.opts.data, {"do_not_show_images": True}):
                seen["media"] = [media.MediaResult("av", None, 24.0, path=v1)]
                _, hidden_out = tab_p("video", dict(common))
                seen.pop("media")
            checks["outputs: do_not_show_images hides gallery, players, and download list while keeping latest"] = (
                hidden_out[0] == []
                and not hidden_out[1].get("visible", True)
                and not hidden_out[2].get("visible", True)
                and not hidden_out[3].get("visible", True)
            )

            # samples_save=False still writes a temp file in native_pipeline.media when is_api is False
            from modules_forge import native_pipeline
            import numpy as np
            np_p = types.SimpleNamespace(is_api=False, native_frames=[np.zeros((2, 8, 8, 3), dtype=np.uint8)], native_audio=None, fps=16.0)
            res_tmp = native_pipeline.media(np_p, 0, "info", saved=None)
            try:
                tmp_ok = len(res_tmp) == 1 and res_tmp[0].path is not None and os.path.isfile(res_tmp[0].path)
            finally:
                for mr in res_tmp:
                    if mr.path and os.path.isfile(mr.path):
                        os.unlink(mr.path)
            checks["outputs: samples_save=False saves temp media file on UI route"] = tmp_ok
    finally:
        api.process_images, processing.process_images = originals
        sd_models.model_data.sd_model = None


def model_selector_checks(checks, demo):
    from modules import sd_models, shared, ui_media_tabs
    from modules_forge import model_index

    video_tab = ui_media_tabs.tabs["video"]
    audio_tab = ui_media_tabs.tabs["audio"]
    video_id = video_tab.model_dropdown._id
    settings_json_id = next(c["id"] for c in demo.get_config_file()["components"] if c.get("props", {}).get("elem_id") == "settings_json")

    deps = demo.get_config_file()["dependencies"]
    select_dep = next(d for d in deps if any(t[0] == video_id and t[1] == "input" for t in d.get("targets", [])))
    sync_dep = next(
        d for d in deps
        if any(t[0] == settings_json_id and t[1] == "change" for t in d.get("targets", []))
        and video_id in d.get("outputs", [])
        and audio_tab.model_banner._id in d.get("outputs", [])
    )

    entries = {
        "/models/StableAudio3.safetensors": {"cls": "StableAudio3"},
        "/models/SDXL.safetensors": {"cls": "SDXL"},
    }
    infos = {
        "MiniMaxH3": stub("MiniMaxH3").sd_checkpoint_info,
        "WAN22_T2V": stub("WAN22_T2V").sd_checkpoint_info,
        "ACEStep15": stub("ACEStep15").sd_checkpoint_info,
        "StableAudio3": types.SimpleNamespace(title="StableAudio3.safetensors [0]", name_for_extra="StableAudio3", filename="/models/StableAudio3.safetensors", family=None),
        "SDXL": types.SimpleNamespace(title="SDXL.safetensors [0]", name_for_extra="SDXL", filename="/models/SDXL.safetensors", family=None),
    }
    infos["MiniMaxH3"].family = stub("MiniMaxH3").family
    infos["WAN22_T2V"].family = stub("WAN22_T2V").family
    infos["ACEStep15"].family = stub("ACEStep15").family

    saved_list = dict(sd_models.checkpoints_list)
    saved_aliases = dict(sd_models.checkpoint_aliases)
    saved_model = sd_models.model_data.sd_model
    try:
        sd_models.checkpoints_list.clear()
        sd_models.checkpoint_aliases.clear()
        for key, info in infos.items():
            sd_models.checkpoints_list[info.title] = info
            sd_models.checkpoint_aliases[info.title] = info
            sd_models.checkpoint_aliases[key] = info

        with mock.patch.object(model_index, "index", return_value=entries):
            v_choices = ui_media_tabs.model_choices("video")
            a_choices = ui_media_tabs.model_choices("audio")
            checks["model selector: model_choices filters DiT and all-in-one checkpoints by kind"] = (
                v_choices == [infos["MiniMaxH3"].title, infos["WAN22_T2V"].title]
                and a_choices == [infos["ACEStep15"].title, infos["StableAudio3"].title]
            )

            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": infos["SDXL"].title}):
                sd_models.model_data.sd_model = types.SimpleNamespace(sd_checkpoint_info=infos["SDXL"], family=None)
                sync_res = demo.fns[sync_dep["id"]].fn()
                sync_map = dict(zip(sync_dep["outputs"], sync_res))
                banner_sdxl_ok = (
                    sync_map[video_id].get("value") is None
                    and sync_map[video_tab.model_banner._id].get("visible") is True
                    and "txt2media" in sync_map[video_tab.model_banner._id].get("value", "")
                    and sync_map[audio_tab.model_banner._id].get("visible") is True
                )

            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": infos["MiniMaxH3"].title}):
                sd_models.model_data.sd_model = stub("MiniMaxH3")
                sync_res = demo.fns[sync_dep["id"]].fn()
                sync_map = dict(zip(sync_dep["outputs"], sync_res))
                banner_av_ok = (
                    sync_map[video_id].get("value") == infos["MiniMaxH3"].title
                    and sync_map[video_tab.model_banner._id].get("visible") is False
                    and sync_map[audio_tab.model_banner._id].get("visible") is True
                    and "the Video tab" in sync_map[audio_tab.model_banner._id].get("value", "")
                )

            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": infos["ACEStep15"].title}):
                sd_models.model_data.sd_model = stub("ACEStep15")
                sync_res = demo.fns[sync_dep["id"]].fn()
                sync_map = dict(zip(sync_dep["outputs"], sync_res))
                banner_audio_ok = (
                    sync_map[audio_tab.model_dropdown._id].get("value") == infos["ACEStep15"].title
                    and sync_map[audio_tab.model_banner._id].get("visible") is False
                    and sync_map[video_tab.model_banner._id].get("visible") is True
                    and "the Audio tab" in sync_map[video_tab.model_banner._id].get("value", "")
                )

            sd_models.model_data.sd_model = None
            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": ""}):
                banner_empty_ok = (
                    ui_media_tabs.model_banner_update("video").get("visible") is True
                    and "No checkpoint loaded" in ui_media_tabs.model_banner_update("video").get("value", "")
                )

            checks["model selector: sync updates dropdowns and mismatch banners accurately across kinds"] = (
                banner_sdxl_ok and banner_av_ok and banner_audio_ok and banner_empty_ok
            )

        # Verify select_model loads once only when selection changes from currently loaded model
        called = []
        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": infos["MiniMaxH3"].title}):
            sd_models.model_data.sd_model = types.SimpleNamespace(sd_checkpoint_info=infos["MiniMaxH3"])
            # Locate UiSettings callback bound inside closure by patching opts.set
            with mock.patch.object(shared.opts, "set", side_effect=lambda k, v: called.append((k, v)) or True), mock.patch.object(shared.opts, "save"):
                demo.fns[select_dep["id"]].fn(infos["MiniMaxH3"].title)
                no_reload_same = called == []
                demo.fns[select_dep["id"]].fn(infos["WAN22_T2V"].title)
                reloads_once_new = called == [("sd_model_checkpoint", infos["WAN22_T2V"].title)]
        checks["model selector: selecting an already-loaded model is a no-op and picking another calls run_settings_single once"] = (
            no_reload_same and reloads_once_new
        )
    finally:
        sd_models.checkpoints_list.clear()
        sd_models.checkpoints_list.update(saved_list)
        sd_models.checkpoint_aliases.clear()
        sd_models.checkpoint_aliases.update(saved_aliases)
        sd_models.model_data.sd_model = saved_model


def run_checks():
    from modules import scripts, ui

    checks = {}
    checks["runners: load_scripts makes scripts_video and scripts_audio"] = isinstance(scripts.scripts_video, scripts.ScriptRunner) and isinstance(scripts.scripts_audio, scripts.ScriptRunner)
    demo = ui.create_ui()
    family_checks(checks)
    runner_checks(checks, demo)
    ui_checks(checks, demo)
    model_selector_checks(checks, demo)
    generation_checks(checks)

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
