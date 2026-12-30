"""CPU regression tests for progress.record_results and progress.restore_progress."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_progress_restore(root: Path) -> None:
    import gradio as gr
    from gradio import blocks as gr_blocks
    from gradio import utils as gr_utils
    from modules import progress, ui_media_tabs

    progress.current_task = None
    progress.pending_tasks.clear()
    progress.finished_tasks.clear()
    progress.recorded_results.clear()

    video_file = root / "clip.mp4"
    audio_file = root / "clip.wav"
    video_file.write_bytes(b"fake-mp4")
    audio_file.write_bytes(b"fake-wav")

    with gr.Blocks(analytics_enabled=False):
        video_comp = gr.Video(visible=False)
        audio_comp = gr.Audio(visible=False)
        files_comp = gr.File(file_count="multiple", visible=False)
        gallery_comp = gr.Gallery()

    # 1. Gradio 6 mutates update dicts in-place during postprocess (delete_none + pop("value")).
    # Recording and restoring a 7-tuple media result must isolate stored update dicts across sends.
    media_task = "task(video-1234567)"
    live_media_res = (
        [],
        gr.update(value=str(video_file), visible=True, label="Video"),
        gr.update(value=str(audio_file), visible=True),
        gr.update(value=[str(video_file)], visible=True),
        '{"job_timestamp": "1"}',
        "<p>info</p>",
        "<p>log</p>",
    )
    progress.record_results(media_task, live_media_res)

    # Simulate Gradio 6 postprocessing the original response in-place.
    for comp, val in zip((video_comp, audio_comp, files_comp), live_media_res[1:4]):
        cleaned = gr_utils.delete_none(val, skip_value=True)
        gr_blocks.postprocess_update_dict(block=comp, update_dict=cleaned, postprocess=False)

    assert "value" not in live_media_res[1], "Expected Gradio 6 postprocess_update_dict to pop 'value' in-place"

    restored_1 = progress.restore_progress(media_task)
    assert len(restored_1) == 7
    assert restored_1[1]["value"] == str(video_file) and restored_1[1]["visible"] is True
    assert restored_1[2]["value"] == str(audio_file) and restored_1[2]["visible"] is True
    assert restored_1[3]["value"] == [str(video_file)] and restored_1[3]["visible"] is True

    # Mutating the first restored response must not corrupt a second restore.
    for comp, val in zip((video_comp, audio_comp, files_comp), restored_1[1:4]):
        cleaned = gr_utils.delete_none(val, skip_value=True)
        gr_blocks.postprocess_update_dict(block=comp, update_dict=cleaned, postprocess=False)

    restored_2 = ui_media_tabs.restore_progress(media_task)
    assert len(restored_2) == 7
    assert restored_2[1]["value"] == str(video_file)
    assert restored_2[2]["value"] == str(audio_file)
    assert restored_2[3]["value"] == [str(video_file)]

    # 2. 4-tuple txt2img/img2img results with update dicts are also copied on record and restore.
    t2i_task = "task(txt2img-abcdefg)"
    live_t2i_res = (
        gr.update(value=[], visible=True),
        '{"prompt": "hi"}',
        "<p>info</p>",
        "<p>log</p>",
    )
    progress.record_results(t2i_task, live_t2i_res)
    gr_blocks.postprocess_update_dict(
        block=gallery_comp,
        update_dict=gr_utils.delete_none(live_t2i_res[0], skip_value=True),
        postprocess=False,
    )
    assert "value" not in live_t2i_res[0]

    restored_t2i = progress.restore_progress(t2i_task)
    assert len(restored_t2i) == 4
    assert restored_t2i[0]["value"] == [] and restored_t2i[0]["visible"] is True

    # 3. Falsy task IDs and non-restorable result shapes (e.g. 3-tuple Extras) must not evict saved tasks.
    progress.record_results(None, ([], "info", "html", "log"))
    progress.record_results("", ([], "info", "html", "log"))
    progress.record_results("task(extras-1111111)", ([], "info", "log"))
    progress.record_results("task(bad-2222222)", "abcd")

    assert [t for t, _ in progress.recorded_results] == [media_task, t2i_task]

    # 4. restore_progress(None) / restore_progress("") must NOT hang when current_task is None.
    for empty_id in (None, ""):
        fallback = progress.restore_progress(empty_id)
        assert len(fallback) == 4
        assert fallback[:3] == (gr.skip(), gr.skip(), gr.skip())
        assert "Couldn't restore progress" in fallback[3]

    media_fallback = ui_media_tabs.restore_progress("task(missing-0000000)")
    assert len(media_fallback) == 7
    assert "Couldn't restore progress" in media_fallback[-1]


def test_progress_restore():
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
        with tempfile.TemporaryDirectory() as scratch:
            check_progress_restore(Path(scratch))
    print("OK")
