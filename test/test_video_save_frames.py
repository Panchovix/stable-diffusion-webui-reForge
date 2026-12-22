import errno
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def run_checks(data):
    import av
    import numpy
    import torch
    from PIL import Image

    from modules import shared
    from modules_forge import media, native_pipeline

    output = data / "samples"
    temp = data / "preview"
    output.mkdir()
    source = torch.from_numpy(numpy.random.default_rng(17).integers(0, 256, (12, 24, 32, 3), dtype=numpy.uint8))
    processing = types.SimpleNamespace(native_frames=[source], fps=12.5, is_api=False)

    def export(stem="sample"):
        return native_pipeline.media(processing, 0, "test video", str(output / f"{stem}.png"))[0]

    def folders():
        return set(output.glob("*.frames-*"))

    def check_frames(folder, expected):
        files = sorted(folder.iterdir())
        assert [file.name for file in files] == [f"{i:05d}.png" for i in range(len(expected))]
        for file, frame in zip(files, expected):
            with Image.open(file) as image:
                assert image.mode == "RGB"
                numpy.testing.assert_array_equal(numpy.asarray(image), numpy.asarray(frame))

    def check_video(file, *, audio=False):
        with av.open(file, "r") as video:
            assert bool(video.streams.audio) == audio
            assert len(list(video.decode(video=0))) == len(source)

    assert shared.opts.video_save_frames is False
    with mock.patch.dict(shared.opts.data, {"temp_dir": str(temp), "video_codec": "h264"}):
        check_video(export("disabled").path)
        assert not folders()
        print("ok   disabled by default")

        shared.opts.data["video_save_frames"] = True
        preview = output / "sample.png"
        Image.fromarray(source[0].numpy()).save(preview)
        preview_bytes = preview.read_bytes()
        result = export()
        check_video(result.path)
        assert Path(result.path) == output / "sample.mp4"
        assert preview.read_bytes() == preview_bytes
        first, = folders()
        check_frames(first, source)
        print("ok   exact RGB, count and order, same location as video, preview preserved")

        processing.native_frames = [255 - source]
        check_video(export().path)
        second, = folders() - {first}
        check_frames(second, 255 - source)
        check_frames(first, source)
        processing.native_frames = [source]
        print("ok   same stem gets a separate directory without overwriting PNGs")

        before = folders()
        with mock.patch.dict(shared.opts.data, video_container="mkv"):
            saved_mkv = export("matroska")
            assert Path(saved_mkv.path) == output / "matroska.mkv"
            check_video(saved_mkv.path)
            mkv_folder, = folders() - before
            check_frames(mkv_folder, source)
        print("ok   MKV saves the same numbered frames")

        before = folders()
        unsaved = native_pipeline.media(processing, 0, "test video")[0]
        assert Path(unsaved.path).parent == temp
        assert sorted(temp.iterdir()) == [Path(unsaved.path)]
        check_video(unsaved.path)
        processing.is_api = True
        api_result = native_pipeline.media(processing, 0, "test video")[0]
        assert api_result.path is None
        check_video(io.BytesIO(media.encode(api_result)))
        assert folders() == before
        print("ok   UI temporary MP4 and API return-only export no frames")

        processing.native_audio = [numpy.zeros((1, 44100), dtype=numpy.float32)]
        processing.native_sample_rate = 44100
        check_video(export("api-saved").path, audio=True)
        av_folder, = folders() - before
        check_frames(av_folder, source)
        processing.native_frames = []
        audio = export("audio")
        with av.open(audio.path, "r") as file:
            assert not file.streams.video and len(file.streams.audio) == 1
        assert folders() == before | {av_folder}
        processing.native_frames = [source]
        processing.native_audio = []
        print("ok   API sample saved with audio exports frames, audio-only sample does not")

        before = folders()
        shared.opts.data["video_codec"] = "h265"
        write_mp4 = media._write_mp4
        attempts = []

        def fallback(result, file, infotext, codec, crf):
            attempts.append(codec)
            assert len(folders() - before) == 1
            if codec == "hevc":
                raise OSError("simulated HEVC failure")
            return write_mp4(result, file, infotext, codec, crf)

        with mock.patch.object(media, "_pick_encoder", return_value="hevc"), mock.patch.object(media, "_write_mp4", side_effect=fallback):
            check_video(export("fallback").path)
        assert attempts == ["hevc", "h264"]
        fallback_folder, = folders() - before
        check_frames(fallback_folder, source)
        shared.opts.data["video_codec"] = "h264"
        print("ok   one set of frames across HEVC to H.264 fallback")

        before = folders()
        with mock.patch.object(media.shutil, "disk_usage", return_value=types.SimpleNamespace(free=1)):
            check_video(export("low-space").path)
        assert folders() == before

        save_image = Image.Image.save

        def fail_second(image, file, *args, **kwargs):
            if os.path.basename(file.name) == "00001.png":
                raise OSError(errno.ENOSPC, "simulated full disk")
            return save_image(image, file, *args, **kwargs)

        with mock.patch.object(Image.Image, "save", fail_second):
            check_video(export("write-failure").path)
        assert folders() == before
        print("ok   low disk space and PNG write failure preserve MP4 and leave no partial directory")

        with mock.patch.object(media, "mp4", side_effect=OSError("simulated MP4 failure")):
            try:
                export("failed-video")
            except OSError as err:
                assert str(err) == "simulated MP4 failure"
            else:
                raise AssertionError("MP4 failure must propagate")
        assert folders() == before
        print("ok   video encoding failure also removes its PNG directory")


def main():
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        importlib.import_module("modules.launch_utils")
        from modules_forge import bootstrap

        bootstrap.initialize()
        from modules import shared_init

        shared_init.initialize()
        run_checks(Path(data))
    print("OK")


def test_video_save_frames():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    main()
