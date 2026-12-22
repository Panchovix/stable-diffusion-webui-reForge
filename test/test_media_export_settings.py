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


def synthetic(frames=6, height=48, width=64, sample_rate=44100, seconds=1):
    import math
    import torch

    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    video = (torch.stack([torch.stack([(xx + k / frames) % 1, yy, (xx * yy + k / 20) % 1], -1) for k in range(frames)]) * 255).byte()
    t = torch.arange(sample_rate * seconds, dtype=torch.float64) / sample_rate
    audio = (0.5 * torch.stack([torch.sin(2 * math.pi * 440 * t), torch.sin(2 * math.pi * 660 * t)])).float()
    return video, audio


def run_checks(data):
    import av
    import gradio as gr
    import numpy
    import torch
    import comfy.model_sampling
    import comfy.supported_models
    from PIL import Image
    from modules import images, modelloader, processing, scripts, sd_models, shared, ui, ui_common, ui_media_tabs, ui_settings
    from modules_forge import families, family_controls, media, video_upscale

    checks = {}
    video, audio = synthetic()
    text = "a cat\nSteps: 20, Sampler: Euler, Seed: 1, Size: 64x48, Version: test"
    mono_audio = audio[:1]

    # 1. video_codec & video_crf helpers + encoding + h265 fallback
    with mock.patch.dict(shared.opts.data, {}):
        shared.opts.data.pop("video_codec", None)
        shared.opts.data.pop("video_crf", None)
        default_helpers = (media.video_codec(), media.video_crf())
    with mock.patch.dict(shared.opts.data, {"video_codec": "h265", "video_crf": 24}):
        h265_helpers = (media.video_codec(), media.video_crf())
    with mock.patch.dict(shared.opts.data, {"video_codec": "vp9", "video_crf": -10}):
        low_bounds = (media.video_codec(), media.video_crf())
    with mock.patch.dict(shared.opts.data, {"video_crf": 99}):
        high_bound = media.video_crf()
    with mock.patch.dict(shared.opts.data, {"video_crf": "bad"}):
        bad_crf = media.video_crf()
    with mock.patch.dict(shared.opts.data, {"video_crf": None}):
        none_crf = media.video_crf()
    checks["video helpers: codec defaults/validation and crf clamping/fallback"] = (
        default_helpers == ("h264", 18)
        and h265_helpers == ("h265", 24)
        and low_bounds == ("h264", 0)
        and high_bound == 51
        and bad_crf == 18
        and none_crf == 18
    )

    av_res = media.MediaResult("av", video, 24.0, audio, 44100, infotext=text)
    with mock.patch.dict(shared.opts.data, {"video_codec": "h264", "video_crf": 5}):
        h264_high = media.encode(av_res)
    with mock.patch.dict(shared.opts.data, {"video_codec": "h264", "video_crf": 45}):
        h264_low = media.encode(av_res)
    with av.open(io.BytesIO(h264_high), mode="r") as c:
        h264_meta = (
            c.streams.video[0].codec_context.name,
            c.streams.video[0].frames,
            c.streams.audio[0].codec_context.name,
            c.metadata.get("comment"),
        )
    with mock.patch.dict(shared.opts.data, video_codec="h264", video_crf=5, video_preset="ultrafast"):
        fast = media.encode(av_res)
    with av.open(io.BytesIO(fast), mode="r") as c:
        checks["video encoding preset affects the bitstream and preserves the frames, audio and infotext"] = (
            fast != h264_high and c.streams.video[0].codec_context.name == "h264"
            and c.streams.video[0].frames == 6 and c.streams.audio[0].codec_context.name == "aac"
            and c.metadata.get("comment") == text
        )
    checks["video encoding: h264 uses video_crf and preserves video+audio+metadata"] = (
        h264_meta == ("h264", 6, "aac", text) and len(h264_high) > len(h264_low)
    )

    with mock.patch.dict(shared.opts.data, video_container="mkv", video_profile="main", video_preset="ultrafast"):
        for codec, expected in (("h264", "h264"), ("h265", "hevc")):
            shared.opts.data["video_codec"] = codec
            item = media.MediaResult("av", video, 24, audio, 44100, infotext=text)
            path = media.save(item, os.path.join(data, f"clip.{codec}.png"))
            with av.open(path) as c:
                stream = c.streams.video[0]
                checks[f"Matroska: {codec} encoding, AAC audio and embedded generation comment"] = (
                    path.endswith(f".{codec}.mkv") and "matroska" in c.format.name
                    and stream.name == expected and (codec != "h264" or stream.profile == "Main")
                    and c.streams.audio[0].name == "aac" and c.metadata.get("COMMENT") == text
                    and len(list(c.decode(stream))) == len(video)
                )

        def fail_hevc_mkv(result, file, info, codec, crf):
            if codec == "hevc":
                file.write(b"bad prefix")
                raise RuntimeError("mock HEVC failure")
            return real_write_mkv(result, file, info, codec, crf)

        real_write_mkv = media._write_mkv
        with mock.patch.object(media, "_pick_encoder", return_value="hevc"), mock.patch.object(media, "_write_mkv", side_effect=fail_hevc_mkv):
            fallback = media.encode(av_res)
        with av.open(io.BytesIO(fallback)) as c:
            checks["HEVC failure retains MKV and retries from byte zero with H.264"] = (
                fallback.startswith(bytes.fromhex("1a45dfa3")) and c.streams.video[0].name == "h264"
                and c.metadata.get("COMMENT") == text
            )
    with mock.patch.dict(shared.opts.data, video_container="webm"):
        checks["unsupported container in old config falls back to MP4"] = media.video_container() == "mp4"

    profiles = {"baseline": "Constrained Baseline", "main": "Main", "high": "High"}
    for preset in ("Automatic", "ultrafast"):
        for profile, expected in profiles.items():
            path = os.path.join(data, f"{preset}-{profile}.mp4")
            with mock.patch.dict(shared.opts.data, video_codec="h264", video_crf=18, video_preset=preset, video_profile=profile):
                media.save(av_res, path)
            with av.open(path) as c:
                stream = c.streams.video[0]
                checks[f"H.264 {profile} with {preset} preset: actual profile, AAC, metadata and decodable frames"] = (
                    stream.profile == expected and c.streams.audio[0].codec_context.name == "aac"
                    and c.metadata.get("comment") == text and len(list(c.decode(stream))) == video.shape[0]
                )

    with mock.patch.dict(shared.opts.data, video_codec="h264", video_crf=0, video_profile="Automatic"):
        lossless = media.encode(av_res)
        with av.open(io.BytesIO(lossless)) as c:
            checks["H.264 lossless retains the automatic profile"] = c.streams.video[0].profile == "High 4:4:4 Predictive"
        for profile in profiles:
            shared.opts.data["video_profile"] = profile
            checks[f"H.264 lossless ignores {profile}"] = media.encode(av_res) == lossless

    with mock.patch.dict(shared.opts.data, {"video_codec": "h265", "video_crf": 24, "video_profile": "baseline"}):
        h265_bytes = media.encode(av_res)
    with av.open(io.BytesIO(h265_bytes), mode="r") as c:
        h265_meta = (
            c.streams.video[0].codec_context.name,
            c.streams.video[0].codec_tag,
            c.streams.video[0].frames,
            c.streams.audio[0].codec_context.name,
            c.metadata.get("comment"),
        )
    h265_frames, h265_fps = media.read_video(io.BytesIO(h265_bytes))
    h265_wave, h265_rate = media.read_audio(io.BytesIO(h265_bytes))
    checks["video encoding: h265 writes hevc/hvc1 with aac audio and reads back cleanly"] = (
        h265_meta == ("hevc", "hvc1", 6, "aac", text)
        and list(h265_frames.shape) == [6, 48, 64, 3]
        and float(h265_fps) == 24.0
        and h265_wave.shape[0] == 2
        and h265_rate == 44100
    )

    with mock.patch.dict(shared.opts.data, {"video_codec": "h265", "video_crf": 20, "video_profile": "baseline"}):
        with mock.patch.object(av.codec, "codecs_available", {"h264", "aac", "flac"}), \
                mock.patch.object(media.logger, "warning") as warn_unavail:
            fb_unavail = media.encode(av_res)
        with av.open(io.BytesIO(fb_unavail), mode="r") as c:
            stream = c.streams.video[0]
            fb_unavail_codec = (stream.codec_context.name, stream.profile, c.streams.audio[0].codec_context.name)

        real_write_mp4 = media._write_mp4

        def fail_hevc(res, f, info, codec_name, crf):
            if codec_name in ("hevc", "libx265"):
                # write partial bytes to verify buffer reset before h264 retry
                if hasattr(f, "write"):
                    f.write(b"CORRUPT_PREFIX")
                raise RuntimeError("mock hevc failure")
            return real_write_mp4(res, f, info, codec_name, crf)

        with mock.patch.object(media, "_write_mp4", side_effect=fail_hevc), \
                mock.patch.object(media.logger, "warning") as warn_err:
            fb_err = media.encode(av_res)
        with av.open(io.BytesIO(fb_err), mode="r") as c:
            fb_err_codec = (c.streams.video[0].codec_context.name, c.streams.video[0].frames, c.streams.audio[0].codec_context.name)

    checks["video fallback: unavailable or failing h265 logs warning and cleanly writes h264"] = (
        warn_unavail.called
        and fb_unavail_codec == ("h264", "High", "aac")
        and warn_err.called
        and fb_err_codec == ("h264", 6, "aac")
    )

    # 2. audio_format: flac, wav, mp3 + fallback when mp3 encoder missing or fails
    with mock.patch.dict(shared.opts.data, {}):
        shared.opts.data.pop("audio_format", None)
        def_aud_fmt = media.audio_format()
    with mock.patch.dict(shared.opts.data, {"audio_format": "ogg"}):
        bad_aud_fmt = media.audio_format()
    aud_res = media.MediaResult("audio", audio=audio, sample_rate=44100, infotext=text)
    mono_res = media.MediaResult("audio", audio=mono_audio, sample_rate=44100, infotext=text)
    loud_res = media.MediaResult("audio", audio=torch.tensor([[2.0, -2.0, 0.5], [-0.5, 1.5, -1.5]]), sample_rate=44100, infotext=text)

    with mock.patch.dict(shared.opts.data, {"audio_format": "flac"}):
        flac_meta = (media.extension(aud_res), media.mime(aud_res), media.audio_writer()[0])
    with mock.patch.dict(shared.opts.data, {"audio_format": "wav"}):
        wav_meta = (media.extension(aud_res), media.mime(aud_res), media.audio_writer()[0])
        wav_path = media.save(aud_res, os.path.join(data, "sample.flac"))
        wav_loud = media.encode(loud_res)
        wav_mono = media.encode(mono_res)
    with av.open(wav_path, mode="r") as c:
        wav_probe = (c.streams.audio[0].codec_context.name, c.streams.audio[0].codec_context.sample_rate, c.streams.audio[0].channels, c.metadata.get("comment"))
    wav_wave, wav_rate = media.read_audio(wav_path)
    loud_wave, _ = media.read_audio(io.BytesIO(wav_loud))
    with av.open(io.BytesIO(wav_mono), mode="r") as c:
        wav_mono_channels = c.streams.audio[0].channels

    checks["audio wav: extension, mime, pcm_s16le layout, clipping, metadata and save path match"] = (
        def_aud_fmt == "flac"
        and bad_aud_fmt == "flac"
        and flac_meta == (".flac", "audio/flac", "flac")
        and wav_meta == (".wav", "audio/wav", "wav")
        and wav_path == os.path.join(data, "sample.wav")
        and aud_res.path == wav_path
        and wav_probe == ("pcm_s16le", 44100, 2, text)
        and wav_mono_channels == 1
        and list(wav_wave.shape) == list(audio.shape)
        and wav_rate == 44100
        and float((wav_wave - audio).abs().max()) <= 2 ** -15
        and float(loud_wave.max()) <= 1.0 and float(loud_wave.min()) >= -1.0
    )

    with mock.patch.dict(shared.opts.data, {"audio_format": "mp3"}):
        mp3_meta = (media.extension(aud_res), media.mime(aud_res), media.audio_writer()[0])
        mp3_path = media.save(aud_res, os.path.join(data, "track.flac"))
        mp3_mono = media.encode(mono_res)
    with av.open(mp3_path, mode="r") as c:
        mp3_probe = (c.streams.audio[0].codec_context.name, c.streams.audio[0].codec_context.sample_rate, c.streams.audio[0].layout.name, c.metadata.get("comment"))
    mp3_wave, mp3_rate = media.read_audio(mp3_path)
    with av.open(io.BytesIO(mp3_mono), mode="r") as c:
        mp3_mono_layout = c.streams.audio[0].layout.name

    checks["audio mp3: extension, mime, encoder, stereo/mono and comment metadata"] = (
        mp3_meta == (".mp3", "audio/mpeg", "mp3")
        and mp3_path == os.path.join(data, "track.mp3")
        and aud_res.path == mp3_path
        and "mp3" in mp3_probe[0]
        and mp3_probe[1:] == (44100, "stereo", text)
        and mp3_mono_layout == "mono"
        and mp3_wave.shape[0] == 2
        and mp3_rate == 44100
    )

    with mock.patch.dict(shared.opts.data, {"audio_format": "mp3"}):
        with mock.patch.object(av.codec, "codecs_available", {"h264", "aac", "flac", "pcm_s16le"}), \
                mock.patch.object(media.logger, "warning") as warn_mp3_missing:
            fb_mp3_meta = (media.extension(aud_res), media.mime(aud_res), media.audio_writer()[0])
            fb_mp3_path = media.save(aud_res, os.path.join(data, "missing_codec.mp3"))
        with av.open(fb_mp3_path, mode="r") as c:
            fb_mp3_codec = c.streams.audio[0].codec_context.name

        with mock.patch.object(media, "_write_mp3", side_effect=RuntimeError("mock mp3 encode error")), \
                mock.patch.object(media.logger, "warning") as warn_mp3_fail:
            fb_buf = io.BytesIO()
            fb_ret = media.mp3(aud_res, fb_buf, text)
            fb_save_path = media.save(aud_res, os.path.join(data, "runtime_fail.mp3"))
        with av.open(io.BytesIO(fb_buf.getvalue()), mode="r") as c:
            fb_buf_codec = c.streams.audio[0].codec_context.name
        with av.open(fb_save_path, mode="r") as c:
            fb_save_codec = c.streams.audio[0].codec_context.name

    checks["audio fallback: missing or failing mp3 warns, falls back to flac, and updates save extension"] = (
        warn_mp3_missing.called
        and fb_mp3_meta == (".flac", "audio/flac", "flac")
        and fb_mp3_path == os.path.join(data, "missing_codec.flac")
        and not os.path.exists(os.path.join(data, "missing_codec.mp3"))
        and fb_mp3_codec == "flac"
        and warn_mp3_fail.called
        and fb_ret == "flac"
        and fb_buf_codec == "flac"
        and fb_save_path == os.path.join(data, "runtime_fail.flac")
        and aud_res.path == fb_save_path
        and not os.path.exists(os.path.join(data, "runtime_fail.mp3"))
        and fb_save_codec == "flac"
    )

    # 3. next_sample_stem
    stem_root = os.path.join(data, "stems_root")
    p_stem = types.SimpleNamespace(outpath_samples=os.path.join(stem_root, "nested"), batch_size=1, n_iter=1, iteration=0, batch_index=0, styles=[], sampler_name="Euler", scheduler="Simple", steps=20, cfg_scale=7.0, negative_prompt="", denoising_strength=None, user=None)
    img_stub = Image.new("RGB", (64, 48))

    with mock.patch.dict(shared.opts.data, {"save_to_dirs": True, "directories_filename_pattern": "[prompt_words]", "samples_filename_pattern": "[seed]", "save_images_add_number": True}):
        stem0 = media.next_sample_stem(p_stem, img_stub, 42, "golden cat")
        expected_dir = os.path.join(stem_root, "nested", "golden cat")
        dir_created = os.path.isdir(expected_dir) and stem0 == os.path.join(expected_dir, "00000-42")
        with open(stem0 + ".mp4", "wb") as f:
            f.write(b"x")
        stem1 = media.next_sample_stem(p_stem, img_stub, 42, "golden cat")
        with open(os.path.join(expected_dir, "00003-42.flac"), "wb") as f:
            f.write(b"x")
        stem4 = media.next_sample_stem(p_stem, img_stub, 42, "golden cat")

    coll_dir = os.path.join(stem_root, "collisions")
    os.makedirs(coll_dir, exist_ok=True)
    p_coll = types.SimpleNamespace(outpath_samples=coll_dir, batch_size=1, n_iter=1, iteration=0, batch_index=0, styles=[], sampler_name="Euler", scheduler="Simple", steps=20, cfg_scale=7.0, negative_prompt="", denoising_strength=None, user=None)
    with mock.patch.dict(shared.opts.data, {"save_to_dirs": False, "samples_filename_pattern": "[seed]-[prompt]", "save_images_add_number": True}):
        for idx, ext in enumerate((".png", ".mp4", ".mkv", ".flac", ".wav", ".mp3", ".webm")):
            with open(os.path.join(coll_dir, f"{5 + idx:05}-7-cat{ext}"), "wb") as f:
                f.write(b"x")
        with mock.patch.object(images, "get_next_sequence_number", return_value=5):
            stem_coll = media.next_sample_stem(p_coll, img_stub, 7, "cat", ext=".webm")

    dots_dir = os.path.join(stem_root, "dots")
    p_dots = types.SimpleNamespace(outpath_samples=dots_dir, batch_size=1, n_iter=1, iteration=0, batch_index=0, styles=[], sampler_name="Euler", scheduler="Simple", steps=20, cfg_scale=7.0, negative_prompt="", denoising_strength=None, user=None)
    with mock.patch.dict(shared.opts.data, {"save_to_dirs": False, "samples_filename_pattern": "[seed]-v1.5.beta", "save_images_add_number": True}):
        dot_num = media.next_sample_stem(p_dots, img_stub, 123, "cat")
    with mock.patch.dict(shared.opts.data, {"save_to_dirs": False, "samples_filename_pattern": "[seed]-v1.5.beta", "save_images_add_number": False}):
        dot_nonumber = media.next_sample_stem(p_dots, img_stub, 123, "cat")
        saved_dot = media.save(media.MediaResult("audio", audio=mono_audio, sample_rate=44100), dot_nonumber + ".flac")

    trunc_dir = os.path.join(stem_root, "trunc")
    p_trunc = types.SimpleNamespace(outpath_samples=trunc_dir, batch_size=1, n_iter=1, iteration=0, batch_index=0, styles=[], sampler_name="Euler", scheduler="Simple", steps=20, cfg_scale=7.0, negative_prompt="", denoising_strength=None, user=None)
    with mock.patch.dict(shared.opts.data, {"save_to_dirs": False, "samples_filename_pattern": "[seed]-[prompt]", "save_images_add_number": False}), \
            mock.patch.object(os, "statvfs", return_value=types.SimpleNamespace(f_namemax=24)):
        trunc_stem = media.next_sample_stem(p_trunc, img_stub, 9, "very_long_prompt_name_here", ext=".mp4")

    checks["next_sample_stem: dir creation, sequence, collision avoidance, dots in pattern, and statvfs truncation"] = (
        dir_created
        and stem1 == os.path.join(expected_dir, "00001-42")
        and stem4 == os.path.join(expected_dir, "00004-42")
        and stem_coll == os.path.join(coll_dir, "00012-7-cat")
        and dot_num == os.path.join(dots_dir, "00000-123-v1.5.beta")
        and dot_nonumber == os.path.join(dots_dir, "123-v1.5.beta")
        and saved_dot == os.path.join(dots_dir, "123-v1.5.beta.flac")
        and os.path.dirname(trunc_stem) == trunc_dir
        and len(os.path.basename(trunc_stem)) <= 20
    )

    # 4. ui_media_tabs outdir_video_samples & outdir_audio_samples routing
    modelloader.load_upscalers()
    scripts.load_scripts()
    panel_calls = []
    orig_create_output_panel = ui_common.create_output_panel

    def spy_output_panel(tabname, outdir, *args, **kwargs):
        panel_calls.append((tabname, outdir))
        return orig_create_output_panel(tabname, outdir, *args, **kwargs)

    vid_dir = os.path.join(data, "out-video")
    aud_dir = os.path.join(data, "out-audio")
    t2i_dir = os.path.join(data, "out-t2i")
    shared_dir = os.path.join(data, "out-shared")

    with mock.patch.object(ui_common, "create_output_panel", side_effect=spy_output_panel), \
            mock.patch.dict(shared.opts.data, {"outdir_video_samples": vid_dir, "outdir_audio_samples": aud_dir, "outdir_txt2img_samples": t2i_dir, "outdir_samples": ""}):
        ui_media_tabs.create_tab("video")
        ui_media_tabs.create_tab("audio")

    def dummy_args(tabname):
        tab = ui_media_tabs.tabs[tabname]
        return [x.value for x in tab.inputs[1:]]

    req = types.SimpleNamespace(username=None)
    with mock.patch.dict(shared.opts.data, {"outdir_video_samples": vid_dir, "outdir_audio_samples": aud_dir, "outdir_txt2img_samples": t2i_dir, "outdir_samples": ""}):
        p_vid = ui_media_tabs.create_processing("video", req, *dummy_args("video"))
        p_aud = ui_media_tabs.create_processing("audio", req, *dummy_args("audio"))
    with mock.patch.dict(shared.opts.data, {"outdir_video_samples": "", "outdir_audio_samples": "", "outdir_txt2img_samples": t2i_dir, "outdir_samples": ""}):
        p_vid_fb = ui_media_tabs.create_processing("video", req, *dummy_args("video"))
        p_aud_fb = ui_media_tabs.create_processing("audio", req, *dummy_args("audio"))
    with mock.patch.dict(shared.opts.data, {"outdir_video_samples": vid_dir, "outdir_audio_samples": aud_dir, "outdir_txt2img_samples": t2i_dir, "outdir_samples": shared_dir}):
        p_vid_global = ui_media_tabs.create_processing("video", req, *dummy_args("video"))

    checks["ui_media_tabs: routes outdir_video_samples and outdir_audio_samples in panel & create_processing"] = (
        ("video", vid_dir) in panel_calls
        and ("audio", aud_dir) in panel_calls
        and p_vid.outpath_samples == vid_dir
        and p_aud.outpath_samples == aud_dir
        and p_vid_fb.outpath_samples == t2i_dir
        and p_aud_fb.outpath_samples == t2i_dir
        and p_vid_global.outpath_samples == shared_dir
    )

    for tabname in ("txt2img", "video"):
        for autoplay, loop in ((False, True), (True, False), (True, True)):
            with mock.patch.dict(shared.opts.data, video_player_auto=autoplay, video_player_loop=loop), gr.Blocks():
                panel = ui_common.create_output_panel(tabname, vid_dir, send_to=False)
            checks[f"{tabname} video output: autoplay {autoplay}, loop {loop} and audio retained"] = (
                panel.video.autoplay is autoplay and panel.video.loop is loop
                and panel.video.include_audio and not panel.video.interactive
            )

    for codec, crf, visible, interactive in (("h264", 18, True, True), ("h264", 0, True, False), ("h265", 18, "hidden", True)):
        with mock.patch.dict(shared.opts.data, video_codec=codec, video_crf=crf, video_profile="main"):
            with gr.Blocks():
                profile = ui_settings.create_setting_component("video_profile")
        checks[f"profile setting with {codec} CRF {crf}: correct availability and saved selection retained"] = (
            profile.visible == visible and profile.interactive is interactive and profile.value == "main"
            and [value for _, value in profile.choices] == list(media.VIDEO_PROFILES)
        )

    # 5. family_auto_apply_defaults
    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    flux3_fam = families.describe(by_name["Flux3"])
    flux3_neg_fam = types.SimpleNamespace(**{**vars(flux3_fam), "defaults": {**flux3_fam.defaults, "negative": "ugly, blurry"}})
    minimax_fam = families.describe(by_name["MiniMaxH3"])

    def make_stub(fam, title="Flux3.safetensors [0]", filename="/models/Flux3.safetensors", shift_val=1.25):
        sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
        sampling.shift = shift_val
        return types.SimpleNamespace(
            family=fam,
            sd_checkpoint_info=types.SimpleNamespace(title=title, filename=filename),
            forge_objects_original=types.SimpleNamespace(unet=types.SimpleNamespace(get_model_object=lambda k: sampling)),
        )

    family_controls.reset()
    with gr.Blocks():
        family_controls.memo.state = gr.State(None)
        t_ctrl = family_controls.create(lambda x: f"auto_t2i_{x}")
        v_ctrl = family_controls.create(lambda x: f"auto_vid_{x}", family_controls.TAB_SECTIONS["video"], media_tab=True)
        t_w, t_h = gr.Slider(value=512), gr.Slider(value=512)
        t_smp, t_sch = gr.Dropdown(choices=["Euler"], value="Euler"), gr.Dropdown(choices=["Simple"], value="Simple")
        t_stp, t_cfg, t_neg = gr.Slider(value=20), gr.Slider(value=7.0), gr.Textbox(value="")
        family_controls.bind_controls("t2i", t_ctrl, t_w, t_h, t_smp, t_sch, t_stp, t_cfg, t_neg, kinds=None)
        v_w, v_h = gr.Slider(value=512), gr.Slider(value=512)
        v_smp, v_sch = gr.Dropdown(choices=["Euler"], value="Euler"), gr.Dropdown(choices=["Simple"], value="Simple")
        v_stp, v_cfg, v_neg = gr.Slider(value=20), gr.Slider(value=7.0), gr.Textbox(value="")
        family_controls.bind_controls("vid", v_ctrl, v_w, v_h, v_smp, v_sch, v_stp, v_cfg, v_neg, kinds=family_controls.VIDEO_KINDS)

    t_tab = family_controls.tabs["t2i"]
    v_tab = family_controls.tabs["vid"]
    outputs_ok = {t_stp, t_cfg, t_neg, v_stp, v_cfg, v_neg} <= set(family_controls.outputs())

    def call_refresh(previous, neg_text=""):
        vals = [neg_text if comp is t_neg else None for comp in family_controls.watched]
        return family_controls.refresh(previous, *vals)

    def call_refresh_ui(previous, neg_text=""):
        vals = [neg_text if comp is t_neg else None for comp in family_controls.watched]
        return family_controls.refresh_ui(previous, *vals)

    from modules_forge import anima38b

    anima_fam = families.describe(by_name["Anima"])
    saved_sd = sd_models.model_data.sd_model
    try:
        sd_models.model_data.sd_model = make_stub(flux3_neg_fam)
        with mock.patch.dict(shared.opts.data, {"family_auto_apply_defaults": True, "sd_checkpoint_load_mode": sd_models.LOAD_MODE_INSTANT}):
            out_prev_none = call_refresh(None, "")
            out_same = call_refresh(out_prev_none[family_controls.memo.state], "")
            out_same_legacy = call_refresh("/models/Flux3.safetensors", "")
            # Switching load_mode or transitioning loaded False->True on the SAME checkpoint must NOT overwrite user steps/cfg/shift
            out_mode_switch = call_refresh(("/models/Flux3.safetensors", False, sd_models.LOAD_MODE_DEFERRED), "")
            with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": sd_models.LOAD_MODE_DEFERRED}), \
                    mock.patch.object(sd_models, "selected_checkpoint_is_loaded", return_value=True):
                out_loaded_flip = call_refresh(("/models/Flux3.safetensors", False, sd_models.LOAD_MODE_DEFERRED), "")
            loaded_flip_key = out_loaded_flip[family_controls.memo.state]
            # First load of an unhashed checkpoint in Load on Generation: calculate_shorthash changes title, filename stays identical -> preserves user edits
            sd_models.model_data.sd_model = make_stub(flux3_neg_fam, title="Flux3.safetensors", filename="/models/Flux3.safetensors")
            with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": sd_models.LOAD_MODE_DEFERRED}), \
                    mock.patch.object(sd_models, "selected_checkpoint_is_loaded", return_value=False):
                out_unhashed = call_refresh(None, "")
            sd_models.model_data.sd_model = make_stub(flux3_neg_fam, title="Flux3.safetensors [abcd1234]", filename="/models/Flux3.safetensors")
            with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": sd_models.LOAD_MODE_DEFERRED}), \
                    mock.patch.object(sd_models, "selected_checkpoint_is_loaded", return_value=True):
                out_hash_flip = call_refresh(out_unhashed[family_controls.memo.state], "")
            hash_flip_key = out_hash_flip[family_controls.memo.state]
            out_empty_neg = call_refresh("/models/old.safetensors", "   ")
            out_keep_neg = call_refresh("/models/old.safetensors", "keep my negative")
            sd_models.model_data.sd_model = make_stub(minimax_fam, title="MiniMaxH3.safetensors [0]", filename="/models/MiniMaxH3.safetensors")
            out_vid_fam = call_refresh("/models/Flux3.safetensors", "")
        sd_models.model_data.sd_model = make_stub(flux3_neg_fam)
        with mock.patch.dict(shared.opts.data, {"family_auto_apply_defaults": False}):
            out_disabled = call_refresh("/models/old.safetensors", "")

        # Anima v2 bundled in Load on Generation: hidden -> visible dual_connector resets to 'Automatic', explicit 'Off' preserved on subsequent refresh
        anima_info_unhashed = types.SimpleNamespace(title="anima_v2.safetensors", filename="/models/anima_v2.safetensors")
        anima_info_hashed = types.SimpleNamespace(title="anima_v2.safetensors [beef1234]", filename="/models/anima_v2.safetensors")
        anima_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
        anima_sampling.shift = 3.0
        anima_loaded_unet = types.SimpleNamespace(get_model_object=lambda k: anima_sampling, is_bundled_v2=True)
        anima_loaded_stub = types.SimpleNamespace(
            family=anima_fam,
            sd_checkpoint_info=anima_info_hashed,
            forge_objects=types.SimpleNamespace(unet=anima_loaded_unet),
            forge_objects_original=types.SimpleNamespace(unet=anima_loaded_unet),
        )
        with mock.patch.dict(shared.opts.data, {"family_auto_apply_defaults": True, "sd_checkpoint_load_mode": sd_models.LOAD_MODE_DEFERRED}), \
                mock.patch.object(anima38b, "find_adapters", return_value={}), \
                mock.patch.object(anima38b, "has_bundled_v2", side_effect=lambda u: bool(getattr(u, "is_bundled_v2", False))):
            sd_models.model_data.sd_model = None
            with mock.patch.object(family_controls, "effective", return_value=(anima_info_unhashed, anima_fam, None)), \
                    mock.patch.object(sd_models, "selected_checkpoint_is_loaded", return_value=False):
                out_anima_def = call_refresh_ui(None, "")
            sd_models.model_data.sd_model = anima_loaded_stub
            with mock.patch.object(family_controls, "effective", return_value=(anima_info_hashed, anima_fam, anima_sampling)), \
                    mock.patch.object(sd_models, "selected_checkpoint_is_loaded", return_value=True):
                out_anima_loaded = call_refresh_ui(out_anima_def[family_controls.memo.state], "")
                out_anima_keep_off = call_refresh_ui(out_anima_loaded[family_controls.memo.state], "")
    finally:
        sd_models.model_data.sd_model = saved_sd
        family_controls.reset()

    expected_shift = flux3_neg_fam.defaults["shift"]
    checks["family_auto_apply_defaults: obeys flag, previous!=None, fresh, v.family!=None, and preserves non-empty negative"] = (
        outputs_ok
        and out_prev_none[t_stp] == gr.update()
        and out_prev_none[t_cfg] == gr.update()
        and out_prev_none[t_neg] == gr.update()
        and out_same[t_stp] == gr.update()
        and out_same[t_cfg] == gr.update()
        and out_same[t_neg] == gr.update()
        and out_same_legacy[t_stp] == gr.update()
        and out_mode_switch[t_stp] == gr.update()
        and out_mode_switch[t_cfg] == gr.update()
        and out_mode_switch[t_neg] == gr.update()
        and "value" not in out_mode_switch[t_ctrl.shift]
        and loaded_flip_key == ("/models/Flux3.safetensors", True, sd_models.LOAD_MODE_DEFERRED)
        and out_loaded_flip[t_stp] == gr.update()
        and out_loaded_flip[t_cfg] == gr.update()
        and out_loaded_flip[t_neg] == gr.update()
        and "value" not in out_loaded_flip[t_ctrl.shift]
        and hash_flip_key == ("/models/Flux3.safetensors", True, sd_models.LOAD_MODE_DEFERRED)
        and out_hash_flip[t_stp] == gr.update()
        and out_hash_flip[t_cfg] == gr.update()
        and out_hash_flip[t_neg] == gr.update()
        and "value" not in out_hash_flip[t_ctrl.shift]
        and out_disabled[t_stp] == gr.update()
        and out_disabled[t_cfg] == gr.update()
        and out_disabled[t_neg] == gr.update()
        and out_disabled[t_ctrl.shift].get("value") == 1.25
        and out_empty_neg[t_stp] == gr.update(value=16)
        and out_empty_neg[t_cfg] == gr.update(value=1.0)
        and out_empty_neg[t_neg] == gr.update(value="ugly, blurry")
        and out_empty_neg[t_ctrl.shift].get("value") == expected_shift
        and out_empty_neg[v_stp] == gr.update()
        and out_empty_neg[v_cfg] == gr.update()
        and out_empty_neg[v_neg] == gr.update()
        and out_keep_neg[t_stp] == gr.update(value=16)
        and out_keep_neg[t_cfg] == gr.update(value=1.0)
        and out_keep_neg[t_neg] == gr.update()
        and out_vid_fam[v_stp] == gr.update(value=20)
        and out_vid_fam[v_cfg] == gr.update(value=1.0)
    )
    checks["Anima v2 bundled hidden->visible dual_connector resets to 'Automatic' on deferred load while preserving explicit 'Off'"] = (
        out_anima_def[t_ctrl.dual_connector] == gr.skip()
        and out_anima_loaded[t_ctrl.dual_connector].get("visible") is True
        and out_anima_loaded[t_ctrl.dual_connector].get("value") == "Automatic"
        and out_anima_loaded[t_ctrl.dual_connector].get("choices") == ["Automatic", "Off"]
        and out_anima_loaded[t_stp] == gr.skip()
        and out_anima_loaded[t_cfg] == gr.skip()
        and "value" not in out_anima_loaded[t_ctrl.shift]
        and out_anima_keep_off[t_ctrl.dual_connector] == gr.skip()
    )

    # 6. video_upscaler_default
    with mock.patch.dict(shared.opts.data, {}):
        shared.opts.data.pop("video_upscaler_default", None)
        ups_def = video_upscale.default_name()
    with mock.patch.dict(shared.opts.data, {"video_upscaler_default": "Lanczos"}):
        ups_valid = (
            video_upscale.default_name() == "Lanczos"
            and video_upscale.default_name(["None", "Lanczos", "Nearest"]) == "Lanczos"
            and video_upscale.default_name(["None", "Nearest"]) == "None"
        )
        with gr.Blocks():
            c_valid = family_controls.create(lambda x: f"ups_ok_{x}", family_controls.TAB_SECTIONS["video"], media_tab=True)
        api_req_none = video_upscale.requested(types.SimpleNamespace(video_upscaler=None, video_upscale_by=None))
    with mock.patch.dict(shared.opts.data, {"video_upscaler_default": "MissingUpscaler"}):
        ups_missing = video_upscale.default_name(["None", "Lanczos", "Nearest"]) == "None"
        with gr.Blocks():
            c_missing = family_controls.create(lambda x: f"ups_miss_{x}", family_controls.TAB_SECTIONS["video"], media_tab=True)

    checks["video_upscaler_default: valid vs invalid/missing upscaler and API requested(p) preserved"] = (
        ups_def == "None"
        and ups_valid
        and ups_missing
        and c_valid.upscaler.value == "Lanczos"
        and c_missing.upscaler.value == "None"
        and api_req_none is None
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        os.environ.pop("GRADIO_TEMP_DIR", None)
        importlib.import_module("modules.launch_utils")
        from modules_forge import bootstrap
        with contextlib.redirect_stdout(io.StringIO()):
            bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        from modules import initialize, sd_models
        sd_models.model_data.was_loaded_at_least_once = True
        initialize.initialize()
        checks = run_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_media_export_settings():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
