import html
import importlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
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
    checks["Family script: default input types and order"] = kinds == [
        "Dropdown", "Slider", "Checkbox", "Checkbox", "Dropdown", "Dropdown", "Slider", "Slider",
        "Dropdown", "Slider", "Checkbox", "Slider",  # Anima connector
        "Dropdown", "Dropdown", "Slider", "Slider", "Textbox",  # MOSS-TARD includes length compensation
        "Number", "Number", "Image", "Image", "Dropdown", "Slider", "Number", "Textbox",
        "Checkbox", "Number", "Number", "Number", "Image", "Image", "Image",
    ] and txt2img.inputs[15] is txt2img.mosstard_length_comp
    checks["Family script: default paste fields and order"] = [x.api for x in txt2img.paste_fields] == [
        "variant", "shift", None, "low_noise_expert", "expert_split", "expert_boundary", "low_noise_cfg",
        None, None, None, None,  # Anima connector
        None, None, None, None, None,  # MOSS-TARD
        "frames", "fps", "video_upscaler", "video_upscale_by", "duration", "lyrics", None, None, None, None,
    ] and txt2img.paste_fields[14].component is txt2img.mosstard_length_comp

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
        and audio.audio_duration is not None and [x.api for x in audio.paste_fields] == ["variant", "shift", None, "low_noise_expert", "expert_split", "expert_boundary", "low_noise_cfg", "duration", "lyrics", None, None, None, None])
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
        "video": ["Comments", "ControlNet", "Extra options", "Family", "Sampler", "Seed", "Spectrum Integrated"], "audio": ["Comments", "Extra options", "Family", "Sampler", "Seed"]}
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
    expected_video_send = {"video_send_to_txt2img", "video_send_to_img2img", "video_send_to_inpaint", "video_send_to_extras"}
    comp_by_elem = {c.get("props", {}).get("elem_id"): c["id"] for c in config["components"] if c.get("props", {}).get("elem_id")}
    deps_list = config["dependencies"]
    video_send_wired = all(
        elem in comp_by_elem
        and any(d.get("targets") == [(comp_by_elem[elem], "click")] for d in deps_list)
        and any(f"switch_to_{elem.removeprefix('video_send_to_')}" in (d.get("js") or "") for d in deps_list if d.get("trigger_after") is not None)
        for elem in expected_video_send
    )
    checks["tabs: Video has Send to buttons (txt2img, img2img, inpaint, extras) wired with switch_to_*; Audio has none"] = (
        expected_video_send <= elems and video_send_wired and not any(x and x.startswith("audio_send_to") for x in elems)
    )

    video, audio = (scripts.scripts_video.script("Family").family, scripts.scripts_audio.script("Family").family)
    checks["Family in the Video tab: Family and Video only, first and last frame as files of bytes, Upscale by 1 to 8 as the API"] = (
        video.audio is None and video.references is None and isinstance(video.first_frame, gr.File) and video.first_frame.type == "binary" and video.upscale_by.maximum == 8.0)
    checks["Family in the Audio tab: Family and Audio with the musical arguments of ACE-Step 1.5"] = (
        audio.video is None and audio.music is not None and audio.audio_recipes is not None
        and [x for x in audio.names if x not in ("variant", "shift", "mu_by_resolution", "ztsnr", "low_noise_expert", "expert_split", "expert_boundary", "low_noise_cfg") and not x.startswith("recipe:")] == ["audio_duration", "lyrics", "bpm", "timesignature", "language", "keyscale", "generate_audio_codes"]
        and list(audio.audio_recipes.panels) == ["sa_conditioning", "ace_encode", "ace_tonemap", "ace_flash_encode", "minimax_music_encode", "yue2_encode"])

    fields = {tab: [x.label for x in infotext_utils.paste_fields[tab]["fields"] if isinstance(x.label, str)] for tab in ("video", "audio")}
    checks["paste: the media tabs take Prompt, Steps, Seed and the fields of their kind from an infotext"] = (
        {"Prompt", "Negative prompt", "CFG scale", "Size-1", "Steps", "Seed", "Frames", "FPS"} <= set(fields["video"]) and {"Prompt", "Batch size", "Steps", "Seed", "Duration", "Lyrics"} <= set(fields["audio"])
        and infotext_utils.paste_fields["video"]["override_settings_component"] is not None)
    pasted = {x.component.elem_id: x.function({"Audio encode recipe": "ace15_encode", "Audio encode recipe arguments": '{"bpm": 90, "keyscale": "A minor"}'})
              for x in infotext_utils.paste_fields["audio"]["fields"] if x.function is not None and "family_" in (x.component.elem_id or "")}
    checks["paste: the ACE-Step 1.5 arguments of an infotext, the defaults for the ones it does not have"] = (
        pasted.get("audio_family_bpm") == 90 and pasted.get("audio_family_keyscale") == "A minor" and pasted.get("audio_family_timesignature") == "2" and pasted.get("audio_family_generate_audio_codes") is True)

    from modules_forge import family_controls, family_hints
    file_attrs = ("first_frame", "last_frame", "reference_images", "reference_videos", "reference_video_audios", "reference_audios",
                  "control_video", "pose_video", "face_video", "background_video", "character_mask")
    multi_attrs = {"reference_images", "reference_videos", "reference_video_audios", "reference_audios"}
    preview_ids = {f"video_family_{name}_preview" for name in file_attrs}
    input_ids = {getattr(comp, "elem_id", None) for comp in video.inputs}
    checks["video modes: UI builds Radio, binary gr.File boxes, non-participating previews, and generic video_cond recipe panel"] = (
        isinstance(video.video_mode, gr.Radio)
        and [c[0] if isinstance(c, tuple) else c for c in video.video_mode.choices] == list(family_controls.VIDEO_MODES)
        and all(isinstance(getattr(video, attr), gr.File) and getattr(video, attr).type == "binary" for attr in file_attrs)
        and all(getattr(video, attr).file_count == "multiple" for attr in multi_attrs)
        and preview_ids <= elems and not (preview_ids & input_ids)
        and isinstance(video.camera_pose, gr.Dropdown) and list(video.camera_pose.choices) == [(c, c) for c in family_hints.CAMERA_POSES]
        and video.video_recipes is not None
        and set(video.video_recipes.panels) == {"wan_camera", "wan_animate", "wan_animate2", "wan_scail"}
        and "wan_dancer" not in video.video_recipes.panels
        and list(video.video_recipes.panels["wan_camera"].fields) == ["speed", "fx", "fy", "cx", "cy"]
    )
    cam_pasted = {
        x.component.elem_id: x.function({"Camera pose": "Zoom In", "Wan recipe": "wan_camera", "Wan recipe arguments": '{"speed": 2.25, "fx": 0.6}'})
        for x in infotext_utils.paste_fields["video"]["fields"]
        if x.function is not None and "family_" in (x.component.elem_id or "")
    }
    scail_pasted = {
        x.component.elem_id: x.function({"Wan recipe": "wan_scail", "Wan recipe arguments": '{"replacement_mode": true, "pose_strength": 0.8}'})
        for x in infotext_utils.paste_fields["video"]["fields"]
        if x.function is not None and "family_" in (x.component.elem_id or "")
    }
    checks["paste: Video tab restores mode, Camera pose, and generic Wan recipe arguments from infotext"] = (
        cam_pasted.get("video_family_video_mode") == "Camera"
        and cam_pasted.get("video_family_camera_pose") == "Zoom In"
        and cam_pasted.get("video_family_wan_camera_speed") == 2.25
        and cam_pasted.get("video_family_wan_camera_fx") == 0.6
        and cam_pasted.get("video_family_wan_camera_fy") == 0.5
        and scail_pasted.get("video_family_video_mode") == "Animate"
        and scail_pasted.get("video_family_wan_scail_replacement_mode") is True
        and scail_pasted.get("video_family_wan_scail_pose_strength") == 0.8
    )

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
    from modules_forge import main_thread, media

    seen = {}

    def fabricated(p):
        seen["p"] = p
        return processing.Processed(p, [Image.new("RGB", (64, 48))], seed=1, info="x", infotexts=["x"], media=seen.get("media", []))

    app = FastAPI()
    api.Api(app, call_queue.queue_lock)
    client = TestClient(app)
    originals = api.process_images, processing.process_images
    api.process_images = processing.process_images = fabricated
    inline = mock.patch.object(main_thread, "run_and_wait_result", lambda fn, *a, **kw: fn(*a, **kw))
    inline.start()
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
              "reference_images", "reference_videos", "reference_video_audios", "reference_audios", "control_video", "pose_video", "face_video", "background_video", "character_mask",
              "video_upscaler", "video_upscale_by", "duration", "lyrics", "recipes", "override_settings", "stage_sigmas", "camera_pose")
    common = {"prompt": "a cat on a boat", "negative_prompt": "blurry", "steps": 9, "sampler_name": "Euler", "scheduler": "Karras", "cfg_scale": 1.5, "seed": 1234, "n_iter": 2}
    try:
        sd_models.model_data.sd_model = stub("MiniMaxH3")
        tab, out = tab_p("video", dict(common, width=320, height=192, frames=41, fps=12.5, video_mode="Image", first_frame=png, upscaler="Lanczos", upscale_by=1.5))
        ref, status = api_p(dict(common, width=320, height=192, frames=41, fps=12.5, first_frame=base64.b64encode(png).decode(), video_upscaler="Lanczos", video_upscale_by=1.5))
        diff = differ(tab, ref)
        checks["parity: a video request from the Video tab builds the p of the same request to /sdapi/v1/txt2img"] = status == 200 and tab is not None and diff == []
        checks["parity: the first frame reaches p as the bytes of the file, as from the API"] = tab is not None and tab.first_frame == png and tab.scripts is scripts.scripts_video and not tab.is_api
        text_only, _ = tab_p("video", dict(common, width=320, height=192, frames=41, fps=12.5, video_mode="Text", first_frame=png))
        checks["video modes: Text mode leaves out leftover first_frame from other modes"] = text_only is not None and text_only.first_frame is None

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
            tab, out = tab_p("video", dict(common, frames=41, fps=12.5, video_mode="Image", first_frame=png, override_settings=["Model hash: test_MiniMaxH3"]))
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
            ref_runs, _ = tab_p("video", dict(common, variant="ref2va"))
            made, out = tab_p("video", dict(common, variant="distilled"))
            detail = client.post("/sdapi/v1/txt2img", json=dict(common, variant="distilled")).json().get("detail") or "?"
            checks["variant: the Video tab accepts ref2va and refuses a variant of another family with the message of the API"] = (
                runs is not None and runs.variant == "fl2va" and ref_runs is not None and ref_runs.variant == "ref2va" and made is None and html.escape(detail) in out[-1])
        for name in ("MiniMaxH3", "Anima"):
            sd_models.checkpoint_aliases.pop(f"test_{name}")

        # F3 Video mode parity across First & last frame, unlimited References, Control, Camera, Voice, and Animate
        png2_buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 120, 220)).save(png2_buf, format="PNG")
        png2 = png2_buf.getvalue()
        img_refs = []
        for idx in range(5):
            buf = io.BytesIO()
            Image.new("RGB", (16, 16), (idx * 40, 20, 200 - idx * 30)).save(buf, format="PNG")
            img_refs.append(buf.getvalue())
        vid_refs = [f"vid-{i}".encode() for i in range(4)]
        vaud_refs = [f"vaud-{i}".encode() for i in range(4)]
        aud_refs = [f"aud-{i}".encode() for i in range(4)]

        sd_models.model_data.sd_model = stub("MiniMaxH3")
        for cname in ("MiniMaxH3", "WAN22_T2V"):
            sd_models.checkpoint_aliases[f"test_{cname}"] = types.SimpleNamespace(title=f"{cname}.safetensors [0]", name_for_extra=cname, filename=f"/models/{cname}.safetensors", family=stub(cname).family)
        try:
            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "test_MiniMaxH3"}):
                tab, _ = tab_p("video", dict(common, frames=41, fps=24.0, video_mode="First & last frame", first_frame=png, last_frame=png2))
                ref, status = api_p(dict(common, frames=41, fps=24.0, first_frame=base64.b64encode(png).decode(), last_frame=base64.b64encode(png2).decode()))
                checks["video modes: First & last frame reaches p as raw bytes matching the API"] = (
                    status == 200 and tab is not None and differ(tab, ref) == [] and tab.first_frame == png and tab.last_frame == png2)

                tab, _ = tab_p("video", dict(common, frames=41, fps=24.0, variant="ref2va", video_mode="References",
                                             reference_images=img_refs, reference_videos=vid_refs, reference_video_audios=vaud_refs, reference_audios=aud_refs))
                ref, status = api_p(dict(common, frames=41, fps=24.0, variant="ref2va",
                                         reference_images=[base64.b64encode(x).decode() for x in img_refs],
                                         reference_videos=[base64.b64encode(x).decode() for x in vid_refs],
                                         reference_video_audios=[base64.b64encode(x).decode() for x in vaud_refs],
                                         reference_audios=[base64.b64encode(x).decode() for x in aud_refs]))
                checks["video modes: References sends unlimited reference lists (>3) byte-for-byte as the API"] = (
                    status == 200 and tab is not None and differ(tab, ref) == []
                    and len(tab.reference_images) == 5 and len(tab.reference_videos) == 4
                    and len(tab.reference_video_audios) == 4 and len(tab.reference_audios) == 4)

            sd_models.model_data.sd_model = stub("WAN21_FunControl2V")
            tab, _ = tab_p("video", dict(common, frames=41, fps=16.0, video_mode="Control", control_video=b"ctrl-bin", first_frame=png))
            ref, status = api_p(dict(common, frames=41, fps=16.0, control_video=base64.b64encode(b"ctrl-bin").decode(), first_frame=base64.b64encode(png).decode()))
            checks["video modes: Control (wan_fun_control) matches API byte-for-byte"] = (
                status == 200 and tab is not None and differ(tab, ref) == [] and tab.control_video == b"ctrl-bin" and tab.first_frame == png)

            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "test_WAN22_T2V"}):
                sd_models.model_data.sd_model = stub("WAN22_T2V")
                tab, _ = tab_p("video", dict(common, frames=41, fps=16.0, variant="fun_control", video_mode="Control", control_video=b"ctrl22", reference_images=[png, png2]))
                ref, status = api_p(dict(common, frames=41, fps=16.0, variant="fun_control", control_video=base64.b64encode(b"ctrl22").decode(),
                                         reference_images=[base64.b64encode(png).decode(), base64.b64encode(png2).decode()]))
                checks["video modes: Control variant (wan22_fun_control) passes control_video + references as the API"] = (
                    status == 200 and tab is not None and differ(tab, ref) == [] and tab.reference_images == [png, png2])
        finally:
            for cname in ("MiniMaxH3", "WAN22_T2V"):
                sd_models.checkpoint_aliases.pop(f"test_{cname}", None)

        sd_models.model_data.sd_model = stub("WAN21_Camera")
        tab, _ = tab_p("video", dict(common, frames=41, fps=16.0, video_mode="Camera", first_frame=png, camera_pose="Pan Right",
                                     **{"recipe:wan_camera:speed": 1.75, "recipe:wan_camera:fx": 0.5}))
        ref, status = api_p(dict(common, frames=41, fps=16.0, first_frame=base64.b64encode(png).decode(), camera_pose="Pan Right", recipes={"wan_camera": {"speed": 1.75}}))
        static_tab, _ = tab_p("video", dict(common, frames=41, fps=16.0, video_mode="Camera", camera_pose="Static"))
        text_cam, _ = tab_p("video", dict(common, frames=41, fps=16.0, video_mode="Text", first_frame=png, camera_pose="Zoom In",
                                          **{"recipe:wan_camera:speed": 2.0}))
        checks["video modes: Camera passes pose + non-default scalars as the API, ignores Static, and Text mode drops leftover camera/file fields"] = (
            status == 200 and tab is not None and differ(tab, ref) == []
            and tab.recipes == {"wan_camera": {"speed": 1.75}}
            and static_tab is not None and static_tab.camera_pose is None and static_tab.recipes is None
            and text_cam is not None and text_cam.first_frame is None and text_cam.camera_pose is None and text_cam.recipes is None)

        sd_models.model_data.sd_model = stub("WAN22_S2V")
        tab, _ = tab_p("video", dict(common, frames=41, fps=16.0, video_mode="Voice", reference_audios=[b"aud-a", b"aud-b"], reference_images=[png], control_video=b"pose-v"))
        ref, status = api_p(dict(common, frames=41, fps=16.0, reference_audios=[base64.b64encode(b"aud-a").decode(), base64.b64encode(b"aud-b").decode()],
                                 reference_images=[base64.b64encode(png).decode()], control_video=base64.b64encode(b"pose-v").decode()))
        checks["video modes: Voice (wan_s2v) passes reference audios, images, and control_video as the API"] = (
            status == 200 and tab is not None and differ(tab, ref) == [])

        sd_models.model_data.sd_model = stub("WAN22_Animate")
        tab, _ = tab_p("video", dict(common, frames=41, fps=16.0, video_mode="Animate", reference_images=[png], pose_video=b"pose",
                                     face_video=b"face", background_video=b"bg", character_mask=png2,
                                     **{"recipe:wan_animate:continue_motion_max_frames": 8, "recipe:wan_animate:video_frame_offset": 4}))
        ref, status = api_p(dict(common, frames=41, fps=16.0,
                                 reference_images=[base64.b64encode(png).decode()],
                                 pose_video=base64.b64encode(b"pose").decode(),
                                 face_video=base64.b64encode(b"face").decode(),
                                 background_video=base64.b64encode(b"bg").decode(),
                                 character_mask=base64.b64encode(png2).decode(),
                                 recipes={"wan_animate": {"continue_motion_max_frames": 8, "video_frame_offset": 4}}))
        checks["video modes: Animate passes binary character_mask (bytes), pose/face/bg videos, and non-default recipe args as the API"] = (
            status == 200 and tab is not None and differ(tab, ref) == [] and isinstance(tab.character_mask, bytes) and tab.character_mask == png2)

        sd_models.model_data.sd_model = stub("WAN21_SCAIL")
        tab, _ = tab_p("video", dict(common, frames=41, fps=16.0, video_mode="Animate", pose_video=b"scail-p", reference_images=[png],
                                     **{"recipe:wan_scail:replacement_mode": True, "recipe:wan_scail:pose_strength": 0.6}))
        ref, status = api_p(dict(common, frames=41, fps=16.0, pose_video=base64.b64encode(b"scail-p").decode(),
                                 reference_images=[base64.b64encode(png).decode()],
                                 recipes={"wan_scail": {"replacement_mode": True, "pose_strength": 0.6}}))
        checks["video modes: Animate (wan_scail) passes boolean/float recipe args as the API"] = (
            status == 200 and tab is not None and differ(tab, ref) == [] and tab.recipes == {"wan_scail": {"replacement_mode": True, "pose_strength": 0.6}})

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

        # F4 Audio generic recipe parity across StableAudio, ACEStep, MiniMaxMusic3, and YuE2
        from modules_forge import native_pipeline
        sd_models.model_data.sd_model = stub("StableAudio")
        tab, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:sa_conditioning:__enable__": False, "recipe:sa_conditioning:seconds_start": 0.0}))
        checks["audio recipes: StableAudio keeps sa_conditioning off by default"] = (
            tab is not None and tab.recipes is None and "sa_conditioning" not in native_pipeline.chosen(tab, stub("StableAudio").family))
        tab_on, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:sa_conditioning:__enable__": True, "recipe:sa_conditioning:seconds_start": 0.0}))
        ref_on, status_on = api_p(dict(common, recipes={"sa_conditioning": True}))
        tab_arg, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:sa_conditioning:__enable__": True, "recipe:sa_conditioning:seconds_start": 5.5}))
        ref_arg, status_arg = api_p(dict(common, recipes={"sa_conditioning": {"seconds_start": 5.5}}))
        checks["audio recipes: StableAudio enables sa_conditioning (bool or dict) matching the API and chosen()"] = (
            status_on == 200 and tab_on is not None and differ(tab_on, ref_on) == [] and tab_on.recipes == {"sa_conditioning": True}
            and native_pipeline.chosen(tab_on, stub("StableAudio").family).get("sa_conditioning") == {}
            and status_arg == 200 and tab_arg is not None and differ(tab_arg, ref_arg) == [] and tab_arg.recipes == {"sa_conditioning": {"seconds_start": 5.5}})

        sd_models.model_data.sd_model = stub("ACEStep")
        tab_def, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:ace_encode:__enable__": True, "recipe:ace_encode:lyrics_strength": 1.0,
                                                                    "recipe:ace_tonemap:__enable__": True, "recipe:ace_tonemap:multiplier": 1.0}))
        tab_off, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:ace_encode:__enable__": True, "recipe:ace_encode:lyrics_strength": 0.75,
                                                                    "recipe:ace_tonemap:__enable__": False, "recipe:ace_tonemap:multiplier": 1.4}))
        ref_off, status_off = api_p(dict(common, recipes={"ace_encode": {"lyrics_strength": 0.75}, "ace_tonemap": None}))
        chosen_off = native_pipeline.chosen(tab_off, stub("ACEStep").family)
        checks["audio recipes: ACEStep supports optional toggle disable (-> None) and scalar overrides matching the API"] = (
            tab_def is not None and tab_def.recipes is None
            and status_off == 200 and tab_off is not None and differ(tab_off, ref_off) == []
            and tab_off.recipes == {"ace_encode": {"lyrics_strength": 0.75}, "ace_tonemap": None}
            and chosen_off.get("ace_encode") == {"lyrics_strength": 0.75} and chosen_off.get("ace_tonemap") is None)

        sd_models.model_data.sd_model = stub("MiniMaxMusic3")
        tab_mm_def, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:minimax_music_encode:cfg_scale": 1.7, "recipe:minimax_music_encode:top_k": 50}))
        tab_mm, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:minimax_music_encode:cfg_scale": 2.5, "recipe:minimax_music_encode:top_k": 40}))
        ref_mm, status_mm = api_p(dict(common, recipes={"minimax_music_encode": {"cfg_scale": 2.5, "top_k": 40}}))
        checks["audio recipes: MiniMaxMusic3 omits defaults and passes modified required recipe args as the API"] = (
            tab_mm_def is not None and tab_mm_def.recipes is None
            and status_mm == 200 and tab_mm is not None and differ(tab_mm, ref_mm) == []
            and tab_mm.recipes == {"minimax_music_encode": {"cfg_scale": 2.5, "top_k": 40}})

        sd_models.model_data.sd_model = stub("YuE2")
        tab_y_def, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:yue2_encode:mode": "full", "recipe:yue2_encode:temperature": 1.0, "recipe:yue2_encode:top_p": 0.95,
                                                                       "recipe:yue2_encode:top_k": 100, "recipe:yue2_encode:repetition_penalty": 1.2,
                                                                       "recipe:yue2_encode:abc": "", "recipe:yue2_encode:cfg_scale": None}))
        tab_y_blank, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:yue2_encode:cfg_scale": ""}))
        tab_y, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:yue2_encode:mode": "melody", "recipe:yue2_encode:abc": "X:1\nK:C\nCDEF", "recipe:yue2_encode:cfg_scale": 2.0}))
        ref_y, status_y = api_p(dict(common, recipes={"yue2_encode": {"mode": "melody", "abc": "X:1\nK:C\nCDEF", "cfg_scale": 2.0}}))
        checks["audio recipes: YuE2 handles cfg_scale=None/blank and abc='' cleanly and passes edits as the API"] = (
            tab_y_def is not None and tab_y_def.recipes is None
            and tab_y_blank is not None and tab_y_blank.recipes is None
            and status_y == 200 and tab_y is not None and differ(tab_y, ref_y) == []
            and tab_y.recipes == {"yue2_encode": {"mode": "melody", "abc": "X:1\nK:C\nCDEF", "cfg_scale": 2.0}})

        sd_models.model_data.sd_model = stub("AceMusicFlash")
        tab_af_def, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:ace_flash_encode:use_abc": False, "recipe:ace_flash_encode:plan": "", "recipe:ace_flash_encode:abc": "", "recipe:ace_flash_encode:loop_depth": 2}))
        tab_af, _ = tab_p("audio", dict(common, audio_duration=0, **{"recipe:ace_flash_encode:use_abc": True, "recipe:ace_flash_encode:plan": "bpm: 140\nlanguage: ja", "recipe:ace_flash_encode:abc": "X:1\nK:A\nABcd", "recipe:ace_flash_encode:loop_depth": 4}))
        ref_af, status_af = api_p(dict(common, recipes={"ace_flash_encode": {"use_abc": True, "plan": "bpm: 140\nlanguage: ja", "abc": "X:1\nK:A\nABcd", "loop_depth": 4}}))
        checks["audio recipes: AceMusicFlash omits defaults and passes use_abc, plan, abc and loop_depth as the API"] = (
            tab_af_def is not None and tab_af_def.recipes is None
            and status_af == 200 and tab_af is not None and differ(tab_af, ref_af) == []
            and tab_af.recipes == {"ace_flash_encode": {"use_abc": True, "plan": "bpm: 140\nlanguage: ja", "abc": "X:1\nK:A\nABcd", "loop_depth": 4}})
    finally:
        inline.stop()
        api.process_images, processing.process_images = originals
        sd_models.model_data.sd_model = None


def model_selector_checks(checks, demo):
    from modules import sd_models, shared, ui_media_tabs
    from modules_forge import model_index

    video_tab = ui_media_tabs.tabs["video"]
    audio_tab = ui_media_tabs.tabs["audio"]
    video_id = video_tab.model_dropdown._id
    cfg = demo.get_config_file()
    trigger_id = next(
        (c["id"] for c in cfg["components"] if c.get("props", {}).get("elem_id") == "model_revision_token"),
        None,
    )
    if trigger_id is None:
        trigger_id = next(c["id"] for c in cfg["components"] if c.get("props", {}).get("elem_id") == "settings_json")

    deps = cfg["dependencies"]
    select_dep = next(d for d in deps if any(t[0] == video_id and t[1] == "input" for t in d.get("targets", [])))
    sync_dep = next(
        d for d in deps
        if any(t[0] == trigger_id and t[1] == "change" for t in d.get("targets", []))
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

        # Check the final Blocks graph, where Gradio has renumbered each nested tab's events.
        ids = {c["props"].get("elem_id"): c["id"] for c in cfg["components"]}
        for tab, name, other in ((video_tab, "MiniMaxH3", "WAN22_T2V"), (audio_tab, "ACEStep15", "StableAudio3")):
            targets = {(ids[f"{tab.tabname}_{suffix}"], event) for suffix, event in (
                ("prompt", "submit"), ("generate", "click"), ("restore_progress", "click"))}
            jobs = [d for d in deps if targets.intersection(d["targets"]) and d["outputs"] == [c._id for c in tab.outputs]]
            followups = [d for d in deps if d.get("trigger_after") is not None and tab.model_banner._id in d["outputs"]]
            wired = (
                len(jobs) == len(followups) == 3
                and {d["trigger_after"] for d in followups} == {d["id"] for d in jobs}
                and all(d["outputs"] == [tab.model_banner._id] and not d.get("trigger_only_on_success") for d in followups)
            )
            checks[f"{tab.tabname}: prompt, Generate and restore refresh only their banner, including after errors"] = wired
            if not wired:
                continue

            with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": sd_models.LOAD_MODE_DEFERRED, "sd_model_checkpoint": infos[name].title}), \
                    mock.patch.object(model_index, "index", return_value=entries):
                callbacks = [demo.fns[d["id"]].fn for d in followups]
                sd_models.model_data.sd_model = None
                pending = all("Pending load" in fn()["value"] for fn in callbacks)
                sd_models.model_data.sd_model = stub(name)
                cleared = all(fn()["visible"] is False for fn in callbacks)
                sd_models.model_data.sd_model._te_fallback_notice = "Using built-in encoder"
                fallback = all("Using built-in encoder" in fn()["value"] for fn in callbacks)
                shared.opts.data["sd_model_checkpoint"] = infos[other].title
                changed = all("Pending load" in fn()["value"] for fn in callbacks)
                checks[f"{tab.tabname}: completion reflects the current selection, loaded weights and fallback notices"] = pending and cleared and fallback and changed

        # Verify select_model yields a loading banner when active and loads once only when selection changes
        called = []
        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": infos["MiniMaxH3"].title, "sd_checkpoint_load_mode": sd_models.LOAD_MODE_INSTANT}):
            sd_models.model_data.sd_model = types.SimpleNamespace(sd_checkpoint_info=infos["MiniMaxH3"])
            # Locate UiSettings callback bound inside closure by patching opts.set
            with mock.patch.object(shared.opts, "set", side_effect=lambda k, v: called.append((k, v)) or True), mock.patch.object(shared.opts, "save"):
                list(demo.fns[select_dep["id"]].fn(infos["MiniMaxH3"].title))
                no_reload_same = called == []
                frames = list(demo.fns[select_dep["id"]].fn(infos["WAN22_T2V"].title))
                reloads_once_new = called == [("sd_model_checkpoint", infos["WAN22_T2V"].title)] and len(frames) == 2 and "Loading checkpoint" in frames[0][-1].get("value", "")

        called.clear()
        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": infos["MiniMaxH3"].title}), \
                mock.patch.object(shared.opts, "set", side_effect=lambda k, v: called.append((k, v)) or True), mock.patch.object(shared.opts, "save"):
            frames = list(demo.fns[select_dep["id"]].fn(infos["WAN22_T2V"].title))
            checks["model selector: default mode changes the selection without a loading frame"] = (
                called == [("sd_model_checkpoint", infos["WAN22_T2V"].title)] and len(frames) == 1
                and "Loading checkpoint" not in str(frames[0][-1])
            )

        with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": "Load on Generation", "sd_model_checkpoint": infos["ACEStep15"].title}):
            sd_models.model_data.sd_model = types.SimpleNamespace(sd_checkpoint_info=infos["MiniMaxH3"], family=infos["MiniMaxH3"].family)
            pending_banner = ui_media_tabs.model_banner_update("audio", infos["ACEStep15"], infos["ACEStep15"].family)
            pending_ok = pending_banner.get("visible") is True and "Pending load (Load on Generation)" in pending_banner.get("value", "")

        sd_models.model_data.sd_model = types.SimpleNamespace(
            sd_checkpoint_info=infos["ACEStep15"],
            family=infos["ACEStep15"].family,
            _te_fallback_notice="Text Encoder: built-in (bad.te incompatible)",
            forge_objects=types.SimpleNamespace(_vae_fallback_notice=None),
        )
        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": infos["ACEStep15"].title}):
            fallback_banner = ui_media_tabs.model_banner_update("audio", infos["ACEStep15"], infos["ACEStep15"].family)
            fallback_ok = fallback_banner.get("visible") is True and "bad.te incompatible" in fallback_banner.get("value", "")

        from modules_forge import family_controls
        media_samplers, _ = family_controls.sampler_choices(None, native_only=True)
        classic_samplers, _ = family_controls.sampler_choices(None, native_only=False)
        native_filter_ok = "Euler" in media_samplers and "Euler" in classic_samplers and len(media_samplers) < len(classic_samplers)

        checks["model selector: selecting an already-loaded model is a no-op, picking another streams loading banner, pending/fallback banners show, and media tabs filter classic samplers"] = (
            no_reload_same and reloads_once_new and pending_ok and fallback_ok and native_filter_ok
        )
    finally:
        sd_models.checkpoints_list.clear()
        sd_models.checkpoints_list.update(saved_list)
        sd_models.checkpoint_aliases.clear()
        sd_models.checkpoint_aliases.update(saved_aliases)
        sd_models.model_data.sd_model = saved_model


def video_mode_checks(checks):
    import inspect
    from modules import scripts, sd_models
    from modules_forge import family_controls, family_hints, family_ui, native_pipeline, recipe_ui

    caps = {}
    for cls_name in ("MiniMaxH3", "LTXAV", "WAN22_T2V", "WAN21_FunControl2V", "WAN21_Camera", "WAN22_Camera", "WAN22_S2V", "WAN21_HuMo", "WAN22_Animate", "WAN_Animate2", "WAN21_SCAIL", "WAN21_SCAIL2", "WAN22_WanDancer"):
        fam = stub(cls_name).family
        for var in (None, *(fam.variants or {})):
            caps[(cls_name, var)] = family_ui.video_capabilities(fam, var)

    checks["video capabilities: family_ui derives modes per family and variant while keeping wan_dancer excluded"] = (
        caps[("MiniMaxH3", None)]["modes"] == ("Text", "Image", "First & last frame")
        and caps[("MiniMaxH3", "fl2va")]["modes"] == ("Text", "Image", "First & last frame")
        and caps[("MiniMaxH3", "ref2va")]["modes"] == ("Text", "References")
        and caps[("MiniMaxH3", "ref2va")]["has_video_ref"] is True
        and caps[("LTXAV", None)]["modes"] == ("Text", "Image", "First & last frame")
        and caps[("WAN22_T2V", None)]["modes"] == ("Text",)
        and caps[("WAN22_T2V", "fun_control")]["modes"] == ("Text", "Control")
        and caps[("WAN22_T2V", "fun_control")]["cond_name"] == "wan22_fun_control"
        and caps[("WAN21_FunControl2V", None)]["modes"] == ("Text", "Control")
        and caps[("WAN21_Camera", None)]["modes"] == ("Text", "Camera")
        and caps[("WAN22_Camera", None)]["modes"] == ("Text", "Camera")
        and caps[("WAN22_S2V", None)]["modes"] == ("Text", "Voice")
        and caps[("WAN21_HuMo", None)]["modes"] == ("Text", "Voice")
        and caps[("WAN22_Animate", None)]["modes"] == ("Text", "Animate")
        and caps[("WAN_Animate2", None)]["modes"] == ("Text", "Animate")
        and caps[("WAN21_SCAIL", None)]["modes"] == ("Text", "Animate")
        and caps[("WAN21_SCAIL2", None)]["modes"] == ("Text", "Animate")
        and caps[("WAN22_WanDancer", None)]["modes"] == ("Text",)
        and caps[("WAN22_WanDancer", None)]["cond_name"] is None
    )

    excl_ok = True
    for name, spec in family_hints.RECIPES.items():
        if spec.get("applies_to") != "video_cond" or name in family_ui.EXCLUDED_VIDEO_COND:
            continue
        fn = native_pipeline.recipe(name)
        params = list(inspect.signature(fn).parameters)
        sig = set(params)
        excl = recipe_ui.excluded_params(name, fn, spec)
        field_names = {f.name for f in recipe_ui.recipe_fields(name)}
        expected_skip = ({"vae", "width", "height", "length", "batch_size", "audio_encoder"} | set(params[:2]) | set((spec.get("inputs") or {}).values())) & sig
        if not (expected_skip <= excl) or (expected_skip & field_names):
            excl_ok = False
    checks["recipe_ui: excludes pipeline-injected args and cond inputs dynamically for all video_cond recipes"] = excl_ok

    video = scripts.scripts_video.script("Family").family
    saved_model = sd_models.model_data.sd_model
    try:
        values = [None] * len(family_controls.watched)
        sd_models.model_data.sd_model = stub("MiniMaxH3")
        out_mm = family_controls.refresh(None, *values)
        sd_models.model_data.sd_model = stub("WAN22_T2V")
        out_w22 = family_controls.refresh(None, *values)
        sd_models.model_data.sd_model = stub("WAN21_Camera")
        out_cam = family_controls.refresh(None, *values)

        # Simulate variant switch on MiniMaxH3 -> ref2va and WAN22_T2V -> fun_control, plus mode switch Camera -> Text -> Camera
        sd_models.model_data.sd_model = stub("MiniMaxH3")
        out_ref_var = family_controls._video_mode_updates(video, stub("MiniMaxH3").family, "ref2va", fresh=True)
        out_fc_var = family_controls._video_mode_updates(video, stub("WAN22_T2V").family, "fun_control", fresh=True)
        out_cam_text = family_controls._video_mode_updates(video, stub("WAN21_Camera").family, "None", mode="Text", fresh=False)
        out_cam_back = family_controls._video_mode_updates(video, stub("WAN21_Camera").family, "None", mode="Camera", fresh=False)
    finally:
        sd_models.model_data.sd_model = saved_model

    cam_panel = video.video_recipes.panels["wan_camera"]
    checks["video modes: refresh & variant/mode switching update mode choices and box visibility cleanly"] = (
        out_mm[video.video_mode].get("choices") == ["Text", "Image", "First & last frame"]
        and out_mm[video.video_mode].get("value") == "Text"
        and not any(out_mm[box].get("visible") for box in video.video_mode_boxes.values())
        and out_w22[video.video_mode].get("choices") == ["Text"]
        and out_cam[video.video_mode].get("choices") == ["Text", "Camera"]
        and out_cam[video.video_mode].get("value") == "Camera"
        and out_cam[video.video_mode_boxes["first_frame"]].get("visible") is True
        and out_cam[video.video_mode_boxes["camera_pose"]].get("visible") is True
        and out_cam[cam_panel.container].get("visible") is True
        and out_ref_var[video.video_mode].get("choices") == ["Text", "References"]
        and out_ref_var[video.video_mode].get("value") == "References"
        and all(out_ref_var[video.video_mode_boxes[k]].get("visible") is True for k in ("reference_images", "reference_videos", "reference_video_audios", "reference_audios"))
        and out_fc_var[video.video_mode].get("choices") == ["Text", "Control"]
        and out_fc_var[video.video_mode_boxes["control_video"]].get("visible") is True
        and out_fc_var[video.video_mode_boxes["reference_images"]].get("visible") is True
        and out_cam_text[video.video_mode_boxes["first_frame"]].get("visible") is False
        and out_cam_text[cam_panel.container].get("visible") is False
        and out_cam_back[video.video_mode_boxes["first_frame"]].get("visible") is True
        and out_cam_back[cam_panel.container].get("visible") is True
        and cam_panel.inputs[0] not in out_cam_back
    )


def audio_recipe_checks(checks):
    import inspect
    from modules import infotext_utils, scripts, sd_models
    from modules_forge import family_controls, family_hints, native_pipeline, recipe_ui

    audio = scripts.scripts_audio.script("Family").family
    img2img = scripts.scripts_img2img.script("Family").family
    txt2img = scripts.scripts_txt2img.script("Family").family
    panels = audio.audio_recipes.panels

    checks["audio recipes: UI derives widgets for all 5 recipes with toggles only on optional recipes"] = (
        img2img.audio_recipes is None and txt2img.audio_recipes is None
        and panels["sa_conditioning"].enable is not None and list(panels["sa_conditioning"].fields) == ["seconds_start"]
        and panels["ace_encode"].enable is not None and list(panels["ace_encode"].fields) == ["lyrics_strength"]
        and panels["ace_tonemap"].enable is not None and list(panels["ace_tonemap"].fields) == ["multiplier"]
        and panels["minimax_music_encode"].enable is None and list(panels["minimax_music_encode"].fields) == ["cfg_scale", "top_k"]
        and panels["yue2_encode"].enable is None
        and list(panels["yue2_encode"].fields) == ["mode", "temperature", "top_p", "top_k", "repetition_penalty", "abc", "cfg_scale"]
        and panels["yue2_encode"].fields["cfg_scale"][0].default is None
        and panels["yue2_encode"].fields["cfg_scale"][0].scalar_type is float
        and panels["yue2_encode"].fields["abc"][0].default == ""
    )

    excl_ok = True
    for rname, expected in {
        "sa_conditioning": {"positive", "negative", "seconds_total"},
        "ace_encode": {"clip", "tags", "lyrics"},
        "ace_tonemap": {"model"},
        "minimax_music_encode": {"clip", "text", "lyrics", "duration", "seed"},
        "yue2_encode": {"clip", "text", "lyrics", "duration", "seed"},
    }.items():
        excl = recipe_ui.excluded_params(rname)
        field_names = {f.name for f in recipe_ui.recipe_fields(rname)}
        sig = set(inspect.signature(native_pipeline.recipe(rname)).parameters)
        if not (expected <= excl) or (expected & field_names) or (excl - sig):
            excl_ok = False
    checks["audio recipes: excluded_params derives pipeline-injected args cleanly per recipe"] = excl_ok

    saved_model = sd_models.model_data.sd_model
    try:
        values = [None] * len(family_controls.watched)
        res = {}
        for cname in ("StableAudio", "StableAudio3", "ACEStep", "ACEStep15", "AceMusicFlash", "MiniMaxMusic3", "YuE2", "MiniMaxH3"):
            sd_models.model_data.sd_model = stub(cname)
            out = family_controls.refresh(None, *values)
            res[cname] = {rname: out[p.container]["visible"] for rname, p in panels.items()}
            res[(cname, "extras")] = (
                out[audio.music]["visible"],
                out.get(panels["sa_conditioning"].enable, {}).get("value"),
                out.get(panels["ace_encode"].enable, {}).get("value"),
                out.get(panels["yue2_encode"].fields["cfg_scale"][1], {}).get("value", "MISSING"),
            )
    finally:
        sd_models.model_data.sd_model = saved_model

    checks["audio recipes: refresh shows relevant accordions and resets defaults/toggles across all audio families"] = (
        res["StableAudio"] == {"sa_conditioning": True, "ace_encode": False, "ace_tonemap": False, "ace_flash_encode": False, "minimax_music_encode": False, "yue2_encode": False}
        and res[("StableAudio", "extras")] == (False, False, None, "MISSING")
        and res["StableAudio3"] == {"sa_conditioning": False, "ace_encode": False, "ace_tonemap": False, "ace_flash_encode": False, "minimax_music_encode": False, "yue2_encode": False}
        and res["ACEStep"] == {"sa_conditioning": False, "ace_encode": True, "ace_tonemap": True, "ace_flash_encode": False, "minimax_music_encode": False, "yue2_encode": False}
        and res[("ACEStep", "extras")][2] is True
        and res["ACEStep15"] == {"sa_conditioning": False, "ace_encode": False, "ace_tonemap": False, "ace_flash_encode": False, "minimax_music_encode": False, "yue2_encode": False}
        and res[("ACEStep15", "extras")][0] is True
        and res["AceMusicFlash"] == {"sa_conditioning": False, "ace_encode": False, "ace_tonemap": False, "ace_flash_encode": True, "minimax_music_encode": False, "yue2_encode": False}
        and res["MiniMaxMusic3"] == {"sa_conditioning": False, "ace_encode": False, "ace_tonemap": False, "ace_flash_encode": False, "minimax_music_encode": True, "yue2_encode": False}
        and res["YuE2"] == {"sa_conditioning": False, "ace_encode": False, "ace_tonemap": False, "ace_flash_encode": False, "minimax_music_encode": False, "yue2_encode": True}
        and res[("YuE2", "extras")][3] is None
        and res["MiniMaxH3"] == {"sa_conditioning": False, "ace_encode": False, "ace_tonemap": False, "ace_flash_encode": False, "minimax_music_encode": False, "yue2_encode": False}
    )

    def run_paste(params):
        return {
            x.component.elem_id: x.function(params)
            for x in infotext_utils.paste_fields["audio"]["fields"]
            if x.function is not None and "family_" in (x.component.elem_id or "")
        }

    def it_for(rname, args):
        return native_pipeline.recipe_infotext(family_hints.RECIPES[rname], rname, native_pipeline.recipe(rname), args)

    sd_models.model_data.sd_model = stub("StableAudio")
    sa_on = run_paste({**it_for("sa_conditioning", {"seconds_start": 5.5}), "Text route": "audio"})
    sa_off = run_paste({"Text route": "audio"})
    minimal = run_paste({"Prompt": "ambient synth", "Steps": 20})

    sd_models.model_data.sd_model = stub("ACEStep")
    ace_mix = run_paste({**it_for("ace_encode", {"lyrics_strength": 0.75}), "Text route": "audio"})

    sd_models.model_data.sd_model = stub("MiniMaxMusic3")
    mm_it = run_paste({**it_for("minimax_music_encode", {"cfg_scale": 2.5, "top_k": 40}), "Text route": "audio"})
    mm_def = run_paste({**it_for("minimax_music_encode", {"cfg_scale": 1.7, "top_k": 50}), "Text route": "audio"})

    sd_models.model_data.sd_model = stub("YuE2")
    yue_it = run_paste({**it_for("yue2_encode", {"mode": "melody", "abc": "X:1\nK:C\nCDEF", "cfg_scale": 2.0}), "Text route": "audio"})
    yue_def = run_paste({**it_for("yue2_encode", {"mode": "full", "cfg_scale": None}), "Text route": "audio"})

    sd_models.model_data.sd_model = stub("AceMusicFlash")
    af_it = run_paste({**it_for("ace_flash_encode", {"use_abc": True, "plan": "bpm: 140", "loop_depth": 4}), "Text route": "audio"})
    sd_models.model_data.sd_model = saved_model

    # Verify full connect_paste on yue2 cfg_scale (default=None) returns gr.update(value=2.0) and resets to gr.update(value=None) cleanly
    checks["paste: Audio tab round-trips recipe_infotext -> pasted_recipes -> widgets including optional toggles and cfg_scale=None"] = (
        sa_on.get("audio_family_sa_conditioning_enable") is True
        and sa_on.get("audio_family_sa_conditioning_seconds_start") == 5.5
        and sa_off.get("audio_family_sa_conditioning_enable") is False
        and minimal.get("audio_family_sa_conditioning_enable") is None
        and ace_mix.get("audio_family_ace_encode_enable") is True
        and ace_mix.get("audio_family_ace_encode_lyrics_strength") == 0.75
        and ace_mix.get("audio_family_ace_tonemap_enable") is False
        and mm_it.get("audio_family_minimax_music_encode_cfg_scale") == 2.5
        and mm_it.get("audio_family_minimax_music_encode_top_k") == 40
        and mm_def.get("audio_family_minimax_music_encode_cfg_scale") == 1.7
        and yue_it.get("audio_family_yue2_encode_mode") == "melody"
        and yue_it.get("audio_family_yue2_encode_abc") == "X:1\nK:C\nCDEF"
        and isinstance(yue_it.get("audio_family_yue2_encode_cfg_scale"), dict)
        and yue_it["audio_family_yue2_encode_cfg_scale"].get("value") == 2.0
        and isinstance(yue_def.get("audio_family_yue2_encode_cfg_scale"), dict)
        and yue_def["audio_family_yue2_encode_cfg_scale"].get("value") is None
        and yue_def.get("audio_family_yue2_encode_mode") == "full"
        and af_it.get("audio_family_ace_flash_encode_use_abc") is True
        and af_it.get("audio_family_ace_flash_encode_plan") == "bpm: 140"
        and af_it.get("audio_family_ace_flash_encode_loop_depth") == 4
    )


def tabs1_bugfix_checks(checks):
    import contextlib
    import io
    import types
    from unittest import mock

    import gradio as gr
    from modules import sd_models, sd_vae, shared
    from modules.api import api
    from modules_forge import family_controls, forge_model, role_loader

    # 1. _tab_rendered / _prune_unrendered preserves width=None tabs (e.g. Audio) when anchored components are in root.blocks
    family_controls.reset()
    with gr.Blocks(analytics_enabled=False) as root:
        sampler = gr.Dropdown(label="Sampler")
        audio_acc = gr.Accordion("Audio", visible=False)
    unrendered_comp = gr.Dropdown(label="Hidden")
    family_controls.tabs["audio_keep"] = types.SimpleNamespace(
        width=None, sampler=sampler, controls=types.SimpleNamespace(accordion=None, audio=audio_acc, video=None),
    )
    family_controls.tabs["audio_drop"] = types.SimpleNamespace(
        width=None, sampler=unrendered_comp, controls=types.SimpleNamespace(accordion=None, audio=None, video=None),
    )
    with gr.context.Context.root_block if False else mock.patch.object(gr.context.Context, "root_block", root):
        family_controls._prune_unrendered()
    kept_keys = set(family_controls.tabs.keys())
    family_controls.reset()
    checks["bugfix: _prune_unrendered keeps width=None tab when rendered and drops genuinely unrendered tabs"] = kept_keys == {"audio_keep"}

    # 2. api.set_config applies CHECKPOINT_LOAD_OPTIONS before sd_model_checkpoint (no intermediate callbacks) and rolls back on failure
    ckpt_a = types.SimpleNamespace(filename="/tmp/ckpt_a.safetensors", title="ckpt_a")
    ckpt_b = types.SimpleNamespace(filename="/tmp/ckpt_b.safetensors", title="ckpt_b")
    recorded_calls = []

    fake_data = {
        "sd_model_checkpoint": "ckpt_a",
        "sd_text_encoder": "TE: gemma",
        "sd_vae": "ltx_vae.safetensors",
        "sd_audio_vae": "ltx_audio_vae.safetensors",
    }

    def fake_set(k, v, is_api=False, run_callbacks=True):
        recorded_calls.append((k, v, is_api, run_callbacks))
        if k == "sd_model_checkpoint" and v == "ckpt_fail":
            raise RuntimeError("boom loading ckpt_fail")
        shared.opts.data[k] = v
        return True

    fake_labels = {
        k: types.SimpleNamespace(do_not_save=False, restrict_api=False)
        for k in ("sd_model_checkpoint", "sd_text_encoder", "sd_vae", "sd_audio_vae", "sd_latent_upscaler", "show_progress_in_title")
    }
    aliases = {"ckpt_a": ckpt_a, "ckpt_b": ckpt_b, "ckpt_fail": types.SimpleNamespace(filename="/tmp/ckpt_fail.safetensors", title="ckpt_fail")}
    loaded_dummy = types.SimpleNamespace(sd_checkpoint_info=ckpt_a)
    api_inst = types.SimpleNamespace()

    with mock.patch.dict(shared.opts.data, fake_data, clear=False), \
         mock.patch.object(shared.opts, "data_labels", fake_labels), \
         mock.patch.object(shared.opts, "set", side_effect=fake_set), \
         mock.patch.object(shared.opts, "save"), \
         mock.patch.object(sd_models, "checkpoint_aliases", aliases), \
         mock.patch.object(sd_models.model_data, "sd_model", loaded_dummy), \
         mock.patch.object(family_controls, "role_error", return_value=None):
        shared.opts.data.pop("sd_latent_upscaler", None)
        api.Api.set_config(api_inst, {
            "sd_model_checkpoint": "ckpt_b",
            "show_progress_in_title": False,
            "sd_text_encoder": "TE: qwen",
            "sd_vae": "h3_video_vae.safetensors",
            "sd_audio_vae": "h3_audio_vae.safetensors",
        })
        rollback_caught = False
        try:
            api.Api.set_config(api_inst, {
                "sd_model_checkpoint": "ckpt_fail",
                "sd_vae": "Automatic",
                "sd_audio_vae": "wrong_audio_vae.safetensors",
                "sd_latent_upscaler": "tmp_up",
            })
        except RuntimeError:
            rollback_caught = True
        rolled_back_state = (
            shared.opts.data.get("sd_vae"),
            shared.opts.data.get("sd_audio_vae"),
            "sd_latent_upscaler" in shared.opts.data,
        )

    order_keys = [c[0] for c in recorded_calls[:5]]
    order_cbs = [c[3] for c in recorded_calls[:5]]
    checks["bugfix: Api.set_config orders role options with run_callbacks=False before checkpoint and rolls back on failure"] = (
        set(order_keys[:3]) == {"sd_text_encoder", "sd_vae", "sd_audio_vae"}
        and order_cbs[:3] == [False, False, False]
        and order_keys[3] == "sd_model_checkpoint"
        and order_cbs[3] is True
        and order_keys[4] == "show_progress_in_title"
        and order_cbs[4] is True
        and rollback_caught
        and rolled_back_state == ("h3_video_vae.safetensors", "h3_audio_vae.safetensors", False)
    )

    # 3. sd_vae.load_vae NativeModel mismatch fallback: embedded VAE preserved, role fallback loaded, explicit args still raise
    class DummyNativeModel(forge_model.NativeModel):
        def __init__(self, family, vae):
            self.family = family
            self.sd_checkpoint_info = types.SimpleNamespace(title="dummy_audio")
            self.forge_objects = types.SimpleNamespace(vae=vae)
            self.forge_objects_original = types.SimpleNamespace(vae=vae)
            self.forge_objects_after_applying_lora = types.SimpleNamespace(vae=vae)
            self.first_stage_model = vae.first_stage_model

    embedded_vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(name="embedded_fs"))
    fallback_vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(name="fallback_fs"))
    fam_embedded = types.SimpleNamespace(name="StableAudio", label="Stable Audio Open", roles={})
    fam_with_fallback = types.SimpleNamespace(name="ACEStep15", label="ACE-Step 1.5", roles={"vae": "ace_1.5_vae"})

    m_embedded = DummyNativeModel(fam_embedded, embedded_vae)
    m_fallback = DummyNativeModel(fam_with_fallback, embedded_vae)
    m_no_vae = DummyNativeModel(fam_embedded, types.SimpleNamespace(first_stage_model=None))
    m_no_vae.forge_objects.vae = None

    def fake_role_load_vae(path, family=None):
        if "bad" in path:
            raise RuntimeError("The VAE bad.safetensors makes latents with 24 channels in 3 dimensions, but Stable Audio Open uses 64 channels in 1 dimensions")
        return fallback_vae

    orig_base, orig_loaded = sd_vae.base_vae, sd_vae.loaded_vae_file
    buf = io.StringIO()
    try:
        sd_vae.base_vae = None
        sd_vae.loaded_vae_file = None
        with mock.patch.object(role_loader, "load_vae", side_effect=fake_role_load_vae), \
             mock.patch.object(sd_vae, "apply_vae_reflective_padding"), \
             mock.patch.object(sd_vae, "find_vae", side_effect=lambda name: "/tmp/ace_1.5_vae.safetensors" if name else None), \
             contextlib.redirect_stdout(buf):
            sd_vae.load_vae(m_embedded, "/tmp/bad.safetensors", "specified in settings")
            embedded_preserved = m_embedded.forge_objects.vae is embedded_vae and sd_vae.loaded_vae_file is None

            sd_vae.load_vae(m_fallback, "/tmp/bad.safetensors", "specified in settings")
            fallback_loaded = m_fallback.forge_objects.vae is fallback_vae

            explicit_raised = False
            try:
                sd_vae.load_vae(m_embedded, "/tmp/bad.safetensors", "from commandline argument")
            except RuntimeError:
                explicit_raised = True

            empty_raised = False
            try:
                sd_vae.load_vae(m_no_vae, "/tmp/bad.safetensors", "specified in settings")
            except RuntimeError:
                empty_raised = True
    finally:
        sd_vae.base_vae, sd_vae.loaded_vae_file = orig_base, orig_loaded

    notice_text = buf.getvalue()
    checks["bugfix: sd_vae.load_vae NativeModel falls back cleanly to role/embedded VAE when setting does not fit"] = (
        embedded_preserved
        and fallback_loaded
        and explicit_raised
        and empty_raised
        and "Using the checkpoint VAE instead" in notice_text
        and "Loading ace_1.5_vae.safetensors instead" in notice_text
    )


def tabs2_bugfix_checks(checks):
    import io
    import struct
    from contextlib import redirect_stdout
    from modules_forge import families, family_ui
    import comfy.supported_models

    def write_header_sft(directory, name, tensors):
        raw = json.dumps(tensors).encode("utf-8")
        path = os.path.join(directory, name)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
        return path

    sd15_stub = types.SimpleNamespace(latent_channels=4, sd_checkpoint_info=types.SimpleNamespace(title="sd15.safetensors"))
    with tempfile.TemporaryDirectory() as td:
        ace = write_header_sft(td, "ace_1.5_vae.safetensors", {
            "decoder.layers.1.layers.0.beta": {"dtype": "F32", "shape": [1024], "data_offsets": [0, 0]},
            "decoder.layers.0.weight_v": {"dtype": "F32", "shape": [2048, 64, 7], "data_offsets": [0, 0]},
        })
        h3_audio = write_header_sft(td, "minimax_h3_audio_vae.safetensors", {
            "pre_block.attn.zero_k_bias": {"dtype": "F32", "shape": [1], "data_offsets": [0, 0]},
            "dec_in_proj.weight": {"dtype": "F32", "shape": [2048, 32, 1], "data_offsets": [0, 0]},
        })
        ltx_vid = write_header_sft(td, "ltx-2.5-video-vae.safetensors", {
            "decoder.conv_in_x_t.weight": {"dtype": "F32", "shape": [256, 48], "data_offsets": [0, 0]},
            "decoder.conv_in.weight": {"dtype": "F32", "shape": [2048, 128], "data_offsets": [0, 0]},
        })
        hv_vid = write_header_sft(td, "hunyuan_video_vae.safetensors", {
            "decoder.conv_in.conv.weight": {"dtype": "F32", "shape": [512, 16, 3, 3, 3], "data_offsets": [0, 0]},
        })
        sd_vae_file = write_header_sft(td, "sdxl_vae.safetensors", {
            "decoder.conv_in.weight": {"dtype": "F32", "shape": [512, 4, 3, 3], "data_offsets": [0, 0]},
        })

        with redirect_stdout(io.StringIO()):
            checks["bugfix: family_ui.latent_input detects 1D audio and 3D video VAEs and vae_fits rejects them on SD1.5/SDXL"] = (
                family_ui.vae_input(ace) == (64, 3) and not family_ui.vae_fits(ace, sd15_stub)
                and family_ui.vae_input(h3_audio) == (32, 4) and not family_ui.vae_fits(h3_audio, sd15_stub)
                and family_ui.vae_input(ltx_vid) == (128, 5) and not family_ui.vae_fits(ltx_vid, sd15_stub)
                and family_ui.vae_input(hv_vid) == (16, 5) and not family_ui.vae_fits(hv_vid, sd15_stub)
                and family_ui.vae_input(sd_vae_file) == (4, 4) and family_ui.vae_fits(sd_vae_file, sd15_stub)
            )

    by_name = {cls.__name__: families.describe(cls) for cls in comfy.supported_models.models}
    checks["video capabilities: WAN22_T2V exposes Text by default and Control in fun_control, while MiniMaxH3 fl2va and LTXAV expose Image"] = (
        family_ui.video_capabilities(by_name["WAN22_T2V"])["modes"] == ("Text",)
        and family_ui.video_capabilities(by_name["WAN22_T2V"], "fun_control")["modes"] == ("Text", "Control")
        and family_ui.video_capabilities(by_name["MiniMaxH3"], "fl2va")["modes"] == ("Text", "Image", "First & last frame")
        and family_ui.video_capabilities(by_name["MiniMaxH3"], "ref2va")["modes"] == ("Text", "References")
        and family_ui.video_capabilities(by_name["LTXAV"], "distilled")["modes"] == ("Text", "Image", "First & last frame")
    )


def token_length_checks(checks):
    from modules import sd_hijack

    hijack = sd_hijack.StableDiffusionModelHijack()
    make_clip = lambda payload, clip_name=None: type(
        "TokStub",
        (),
        {
            "cond_stage_model": type("Inner", (), {"clip_name": clip_name})(),
            "tokenize": staticmethod(lambda _text, p=payload: p),
        },
    )()

    checks["sd_hijack: token length standard chunked dict"] = (
        hijack.get_prompt_lengths("a", make_clip({"l": [[(1, 1.0), (2, 1.0)]]})) == (2, None)
    )
    checks["sd_hijack: token length skips MiniMaxMusic3 scalar metadata"] = (
        hijack.get_prompt_lengths(
            "a",
            make_clip({"minimax_music3": [[(10, 1.0), (11, 1.0), (12, 1.0)]], "seed": 12345, "max_audio_frames": 500, "cfg_scale": 1.7, "top_k": 50}),
        )
        == (3, None)
    )
    checks["sd_hijack: token length handles YuE2 flat token lists and scalar metadata"] = (
        hijack.get_prompt_lengths(
            "a",
            make_clip({"prefix": [1, 2, 3, 4], "negative": [1, 2], "cot": "full", "seed": 0}),
        )
        == (4, None)
    )
    checks["sd_hijack: token length skips ACE-Step 1.5 nested dict lm_metadata"] = (
        hijack.get_prompt_lengths(
            "a",
            make_clip({"qwen3_06b": [[(1, 1.0)] * 5], "lm_metadata": {"min_tokens": 100, "seed": 0}}),
        )
        == (5, None)
    )
    checks["sd_hijack: token length metadata-only dict returns 0"] = (
        hijack.get_prompt_lengths("a", make_clip({"seed": 0})) == (0, None)
    )
    checks["sd_hijack: token length handles AceMusicFlashTokenizer chat metadata dict"] = (
        hijack.get_prompt_lengths(
            "a",
            make_clip({"chat": "<|im_start|>", "caption": "a", "lyrics": "", "duration": 30.0, "seed": 0, "use_abc": False, "sampling": {}, "loop_depth": 2}),
        )
        == (0, None)
    )


def opt_in_checks(checks, demo):
    from modules import scripts, shared, ui_media_tabs

    def make_class(name, title, tabs=None):
        return type(
            name,
            (scripts.Script,),
            {
                "media_tabs": tabs,
                "title": lambda self: title,
                "show": lambda self, is_img2img: scripts.AlwaysVisible,
            },
        )

    c_plain = make_class("PlainExt", "Custom Prompt Tool")
    c_explicit_empty = make_class("ExplicitOff", "Refiner Style Blocker", ())
    c_video_only = make_class("VideoOnly", "Video Helper", ("video",))
    c_dyn = make_class("DynPrompts", "Dynamic Prompts v2.17.1")

    s_plain = c_plain()
    s_plain.infotext_fields = [("old", "x")]
    s_plain.controls = ["old_ctrl"]
    s_explicit = c_explicit_empty()
    s_video_only = c_video_only()
    s_dyn = c_dyn()
    fake_txt2img = [s_plain, s_explicit, s_video_only, s_dyn]
    fake_data = [scripts.ScriptClassData(type(x), f"{type(x).__name__}.py", "", type(x).__name__) for x in fake_txt2img]

    checks["opt-in: settings options are registered"] = (
        "media_tab_extra_scripts_video" in shared.opts.data_labels
        and "media_tab_extra_scripts_audio" in shared.opts.data_labels
    )

    with mock.patch.dict(shared.opts.data, {
        "media_tab_extra_scripts_video": ["custom prompt tool", "Refiner Style Blocker", "Uninstalled Extension"],
        "media_tab_extra_scripts_audio": ["Custom Prompt Tool", "Video Helper"],
    }), mock.patch.object(scripts.scripts_txt2img, "scripts", fake_txt2img):
        checks["opt-in: choices exclude explicit media_tabs and MEDIA_SCRIPTS while keeping saved entries"] = (
            scripts.media_opt_in_choices("video") == ["Custom Prompt Tool", "Uninstalled Extension"]
            and scripts.media_opt_in_choices("audio") == ["Custom Prompt Tool"]
        )
        checks["opt-in: media_tabs respects user opt-in case-insensitively and preserves explicit media_tabs precedence"] = (
            set(scripts.media_tabs(c_plain, s_plain)) == {"video", "audio"}
            and scripts.media_tabs(c_explicit_empty, s_explicit) == ()
            and scripts.media_tabs(c_video_only, s_video_only) == ("video",)
            and set(scripts.media_tabs(c_dyn, s_dyn)) == {"video", "audio"}
        )

        by_cls = {type(x): x for x in fake_txt2img}
        cloned = scripts.media_script(c_plain, "video", by_cls)
        checks["opt-in: media_script clones opted-in extension cleanly without aliasing txt2img UI fields"] = (
            cloned is not None
            and cloned is not s_plain
            and cloned.infotext_fields is None
            and cloned.controls is None
            and s_plain.infotext_fields == [("old", "x")]
            and s_plain.controls == ["old_ctrl"]
        )

        with mock.patch.object(scripts, "scripts_data", fake_data):
            video_runner = scripts.ScriptRunner()
            video_runner.initialize_scripts(False, tabname="video")
            audio_runner = scripts.ScriptRunner()
            audio_runner.initialize_scripts(False, tabname="audio")
            checks["opt-in: ScriptRunner loads opted-in txt2img scripts and still blocks explicit media_tabs overrides"] = (
                [type(x).__name__ for x in video_runner.scripts] == ["PlainExt", "VideoOnly", "DynPrompts"]
                and [type(x).__name__ for x in audio_runner.scripts] == ["PlainExt", "DynPrompts"]
            )

    config = demo.get_config_file()
    elems = {c.get("props", {}).get("elem_id") for c in config["components"]}
    checks["opt-in UI: accordion, checkbox group, save and apply buttons exist on both media tabs"] = {
        f"{tab}_{suffix}"
        for tab in ("video", "audio")
        for suffix in (
            "extra_extensions_accordion",
            "extra_extensions_choices",
            "extra_extensions_apply",
            "extra_extensions_save",
            "extra_extensions_status",
        )
    } <= elems

    checks["opt-in UI: opt-in checkbox group stays outside tab.inputs generation args"] = all(
        f"{tab}_extra_extensions_choices" not in {getattr(x, "elem_id", None) for x in ui_media_tabs.tabs[tab].inputs}
        for tab in ("video", "audio")
    )

    with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp_cfg:
        with mock.patch.object(shared, "config_filename", tmp_cfg.name), \
             mock.patch.object(shared.cmd_opts, "freeze_settings", False), \
             mock.patch.dict(shared.opts.data, {"media_tab_extra_scripts_video": []}):
            status = ui_media_tabs._save_extra_extensions("video", ["  Custom Tool  ", "custom tool", "Other Tool"])
            saved = json.loads(open(tmp_cfg.name, encoding="utf-8").read())
            checks["opt-in UI: _save_extra_extensions normalizes deduplicated titles and persists config"] = (
                "Saved 2 opt-in extension(s) for Video" in status
                and shared.opts.data["media_tab_extra_scripts_video"] == ["Custom Tool", "Other Tool"]
                and saved.get("media_tab_extra_scripts_video") == ["Custom Tool", "Other Tool"]
            )


def run_checks():
    from modules import scripts, ui

    checks = {}
    try:
        checks["runners: load_scripts makes scripts_video and scripts_audio"] = isinstance(scripts.scripts_video, scripts.ScriptRunner) and isinstance(scripts.scripts_audio, scripts.ScriptRunner)
        demo = ui.create_ui()
        groups = (
            ("family_checks", lambda: family_checks(checks)),
            ("runner_checks", lambda: runner_checks(checks, demo)),
            ("ui_checks", lambda: ui_checks(checks, demo)),
            ("video_mode_checks", lambda: video_mode_checks(checks)),
            ("audio_recipe_checks", lambda: audio_recipe_checks(checks)),
            ("tabs1_bugfix_checks", lambda: tabs1_bugfix_checks(checks)),
            ("tabs2_bugfix_checks", lambda: tabs2_bugfix_checks(checks)),
            ("model_selector_checks", lambda: model_selector_checks(checks, demo)),
            ("generation_checks", lambda: generation_checks(checks)),
            ("token_length_checks", lambda: token_length_checks(checks)),
            ("opt_in_checks", lambda: opt_in_checks(checks, demo)),
        )
        for group_name, fn in groups:
            try:
                fn()
            except Exception as exc:
                checks[f"{group_name}: raised {type(exc).__name__}: {exc}"] = False
                traceback.print_exc()
    except Exception as exc:
        checks[f"run_checks setup: raised {type(exc).__name__}: {exc}"] = False
        traceback.print_exc()
    finally:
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
