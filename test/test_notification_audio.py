import importlib
import os
import subprocess
import sys
import tempfile
from unittest import mock

import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTIFICATION_JS = os.path.join(ROOT, "javascript", "notification.js")

NODE_JS_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

let unhandledRejections = [];
process.on("unhandledRejection", (err) => {
    unhandledRejections.push(err);
});

async function runNotificationJsChecks(jsPath) {
    const code = fs.readFileSync(jsPath, "utf8");
    let afterUiUpdateCb = null;

    let tabMedia = {
        txt2img: [],
        img2img: [],
        video: [],
        audio: [],
    };

    const audioCalls = [];
    let rejectNextPlay = false;
    const audioEl = {
        volume: 1.0,
        currentTime: 4.25,
        play() {
            audioCalls.push({ volume: this.volume, currentTime: this.currentTime });
            if (rejectNextPlay) {
                rejectNextPlay = false;
                return Promise.reject(new Error("NotAllowedError: autoplay blocked"));
            }
            return Promise.resolve();
        },
    };

    let requestPermCalls = 0;
    const reqBtnListeners = [];
    const reqBtn = {
        isConnected: true,
        addEventListener(ev, fn) {
            if (ev === "click") reqBtnListeners.push(fn);
        },
    };

    const createdNotifications = [];
    let docFocused = true;
    let parentFocused = 0;

    class FakeNotification {
        constructor(title, options) {
            this.title = title;
            this.options = options;
            this.closed = false;
            createdNotifications.push(this);
        }
        close() {
            this.closed = true;
        }
    }
    FakeNotification.permission = "default";
    FakeNotification.requestPermission = () => {
        requestPermCalls += 1;
        return Promise.resolve("granted");
    };

    function makeResultsEl(tab) {
        return {
            querySelectorAll(sel) {
                assert.strictEqual(sel, ".thumbnail-item > img, .thumbnail-item > video");
                return tabMedia[tab] || [];
            },
        };
    }

    const appEl = {
        getElementById(id) {
            if (id === "request_notifications") return reqBtn;
            if (id.endsWith("_results")) {
                const tab = id.slice(0, -"_results".length);
                return makeResultsEl(tab);
            }
            return null;
        },
        querySelector(sel) {
            if (sel === "#audio_notification audio") return audioEl;
            return null;
        },
    };

    const opts = {
        notification_audio: true,
        notification_volume: 35,
        return_grid: false,
    };

    const ctx = {
        generationTabs: ["txt2img", "img2img", "video", "audio"],
        gradioApp: () => appEl,
        onAfterUiUpdate: (fn) => { afterUiUpdateCb = fn; },
        opts,
        document: { hasFocus: () => docFocused },
        Notification: FakeNotification,
        parent: { focus: () => { parentFocused += 1; } },
        Promise,
    };

    vm.runInNewContext(code, ctx);
    assert.strictEqual(typeof afterUiUpdateCb, "function", "must register onAfterUiUpdate callback");

    // Initial update with empty galleries binds #request_notifications once and does not play
    afterUiUpdateCb();
    afterUiUpdateCb();
    assert.strictEqual(reqBtnListeners.length, 1, "#request_notifications listener must bind once");
    reqBtnListeners[0]();
    assert.strictEqual(requestPermCalls, 1, "clicking #request_notifications must request permission");
    assert.strictEqual(audioCalls.length, 0);

    // 1. txt2img generation plays at volume 0.35, resets currentTime=0, and swallows rejected play()
    rejectNextPlay = true;
    audioEl.currentTime = 4.25;
    tabMedia.txt2img = [{ src: "http://127.0.0.1/gradio_api/file=t1.png" }];
    afterUiUpdateCb();
    await new Promise((r) => setImmediate(r));
    assert.strictEqual(audioCalls.length, 1, "txt2img new image must trigger audio.play()");
    assert.ok(Math.abs(audioCalls[0].volume - 0.35) < 1e-9, "volume 35 must map to 0.35");
    assert.strictEqual(audioCalls[0].currentTime, 0, "currentTime must reset to 0 before play()");
    assert.strictEqual(unhandledRejections.length, 0, "rejected play() promise must be caught");

    // Repeated UI updates with unchanged head image must NOT re-trigger
    afterUiUpdateCb();
    afterUiUpdateCb();
    assert.strictEqual(audioCalls.length, 1, "unchanged head image must not re-trigger");

    // 2. img2img generation while txt2img still holds t1.png MUST trigger (per-tab tracking)
    opts.notification_volume = 80;
    audioEl.currentTime = 2.0;
    tabMedia.img2img = [{ src: "http://127.0.0.1/gradio_api/file=i1.png" }];
    afterUiUpdateCb();
    assert.strictEqual(audioCalls.length, 2, "img2img new image must trigger even when txt2img has older thumbnail");
    assert.ok(Math.abs(audioCalls[1].volume - 0.8) < 1e-9);
    assert.strictEqual(audioCalls[1].currentTime, 0);

    // 3. video tab with <video> thumbnail (currentSrc / getAttribute fallback) triggers
    tabMedia.video = [{ getAttribute: (k) => (k === "src" ? "http://127.0.0.1/gradio_api/file=v1.mp4" : null) }];
    afterUiUpdateCb();
    assert.strictEqual(audioCalls.length, 3, "video tab new media must trigger audio.play()");

    // 4. Volume 0 must NOT fall back to 1.0 and must NOT call play()
    opts.notification_volume = 0;
    tabMedia.audio = [{ currentSrc: "http://127.0.0.1/gradio_api/file=a1.png" }];
    afterUiUpdateCb();
    assert.strictEqual(audioEl.volume, 0, "volume 0 must stay 0, never fallback to 1.0");
    assert.strictEqual(audioCalls.length, 3, "volume 0 must skip audio.play()");

    // 5. opts.notification_audio = false suppresses playback live without reload
    opts.notification_audio = false;
    opts.notification_volume = 100;
    tabMedia.txt2img = [{ src: "http://127.0.0.1/gradio_api/file=t2.png" }];
    afterUiUpdateCb();
    assert.strictEqual(audioCalls.length, 3, "notification_audio=false must suppress playback live");

    // Re-enabling notification_audio live works on next generation, and clamps out-of-range volume
    opts.notification_audio = true;
    opts.notification_volume = 150;
    tabMedia.txt2img = [{ src: "http://127.0.0.1/gradio_api/file=t3.png" }];
    afterUiUpdateCb();
    assert.strictEqual(audioCalls.length, 4, "re-enabling notification_audio live must resume playback");
    assert.strictEqual(audioCalls[3].volume, 1.0, "volume >100 must clamp to 1.0");

    // 6. Browser Notification: only when unfocused AND Notification.permission === "granted", with dedup + return_grid
    docFocused = false;
    FakeNotification.permission = "denied";
    tabMedia.img2img = [{ src: "http://127.0.0.1/gradio_api/file=i2.png" }];
    afterUiUpdateCb();
    assert.strictEqual(createdNotifications.length, 0, "must not fire Notification when permission !== granted");

    FakeNotification.permission = "granted";
    opts.return_grid = true;
    opts.notification_volume = undefined;
    // Duplicate entries simulating both .thumbnail-small and .thumbnail-lg in Gradio Gallery
    tabMedia.img2img = [
        { src: "http://127.0.0.1/gradio_api/file=grid.png" },
        { src: "http://127.0.0.1/gradio_api/file=imgA.png" },
        { src: "http://127.0.0.1/gradio_api/file=imgB.png" },
        { src: "http://127.0.0.1/gradio_api/file=grid.png" },
        { src: "http://127.0.0.1/gradio_api/file=imgA.png" },
        { src: "http://127.0.0.1/gradio_api/file=imgB.png" },
    ];
    afterUiUpdateCb();
    assert.strictEqual(audioCalls[audioCalls.length - 1].volume, 1.0, "undefined notification_volume must default to 1.0");
    assert.strictEqual(createdNotifications.length, 1);
    assert.strictEqual(createdNotifications[0].options.body, "Generated 2 images");
    assert.strictEqual(createdNotifications[0].options.icon, "http://127.0.0.1/gradio_api/file=grid.png");
    createdNotifications[0].onclick();
    assert.strictEqual(parentFocused, 1);
    assert.strictEqual(createdNotifications[0].closed, true);

    await new Promise((r) => setImmediate(r));
    assert.strictEqual(unhandledRejections.length, 0);
    console.log("NODE_NOTIFICATION_OK");
}

runNotificationJsChecks(process.argv[1]).catch((err) => {
    console.error(err);
    process.exit(1);
});
"""


def _run_checks():
    from modules import extensions, modelloader, scripts, sd_models, shared, ui, ui_gradio_extensions

    checks = {}

    # 1. find_notification_audio() preference order: data_path > script_path > None, deduped
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = os.path.join(tmp, "data dir #1")
        script_dir = os.path.join(tmp, "script dir")
        os.makedirs(data_dir)
        os.makedirs(script_dir)

        data_mp3 = os.path.join(data_dir, "notification.mp3")
        script_mp3 = os.path.join(script_dir, "notification.mp3")

        # Absent everywhere -> None
        with mock.patch.object(ui, "data_path", data_dir), mock.patch.object(ui, "script_path", script_dir):
            absent_res = ui.find_notification_audio()

        # Directory named notification.mp3 must be ignored
        os.makedirs(data_mp3)
        with mock.patch.object(ui, "data_path", data_dir), mock.patch.object(ui, "script_path", script_dir):
            dir_res = ui.find_notification_audio()
        os.rmdir(data_mp3)

        # Fallback to script_path when only script_path has notification.mp3
        with open(script_mp3, "wb") as f:
            f.write(b"ID3script")
        with mock.patch.object(ui, "data_path", data_dir), mock.patch.object(ui, "script_path", script_dir):
            script_only_res = ui.find_notification_audio()

        # Prefer data_path over script_path when both exist
        with open(data_mp3, "wb") as f:
            f.write(b"ID3data")
        with mock.patch.object(ui, "data_path", data_dir), mock.patch.object(ui, "script_path", script_dir):
            both_res = ui.find_notification_audio()

        # Deduplicated when data_path and script_path refer to the same directory
        same_unnorm = os.path.join(data_dir, ".", "")
        with mock.patch.object(ui, "data_path", same_unnorm), mock.patch.object(ui, "script_path", data_dir):
            same_res = ui.find_notification_audio()

        checks["find_notification_audio prefers data_path over script_path, falls back to script_path, returns None when absent"] = (
            absent_res is None
            and dir_res is None
            and script_only_res == os.path.abspath(script_mp3)
            and both_res == os.path.abspath(data_mp3)
            and same_res == os.path.abspath(data_mp3)
        )

        # 2. notification_audio_html() quotes spaces/#, preserves /: & mtime cachebuster, escapes HTML
        markup_spaces = ui.notification_audio_html(data_mp3)
        mtime_str = str(os.path.getmtime(data_mp3))
        checks["notification_audio_html encodes spaces/# and preserves gradio_api/file= prefix + mtime"] = (
            markup_spaces.startswith('<audio preload="auto" src="gradio_api/file=')
            and markup_spaces.endswith(f'?{mtime_str}"></audio>')
            and "%20" in markup_spaces
            and "%231" in markup_spaces
            and "data dir #1" not in markup_spaces
        )

        # Windows drive letter + backslashes + spaces + # + special HTML chars
        win_raw = r'gradio_api/file=C:\Users\My User\dir #1\a&b"c\notification.mp3?12345.5&x=1'
        with mock.patch.object(ui_gradio_extensions, "webpath", return_value=win_raw):
            markup_win = ui.notification_audio_html("ignored")
        checks["notification_audio_html converts backslashes, preserves Windows drive colon, and HTML-escapes src"] = (
            markup_win == '<audio preload="auto" src="gradio_api/file=C:/Users/My%20User/dir%20%231/a%26b%22c/notification.mp3?12345.5&amp;x=1"></audio>'
        )

        # 3. Minimal gr.Blocks mounts #audio_notification as gr.HTML with visible='hidden'
        with gr.Blocks() as mini_demo:
            gr.HTML(value=markup_spaces, elem_id="audio_notification", visible="hidden")
        mini_cfg = mini_demo.get_config_file()
        mini_comps = [c for c in mini_cfg["components"] if c.get("props", {}).get("elem_id") == "audio_notification"]
        checks["minimal Blocks mounts #audio_notification as gr.HTML with visible='hidden' and native <audio>"] = (
            len(mini_comps) == 1
            and mini_comps[0]["type"] == "html"
            and mini_comps[0]["props"].get("visible") == "hidden"
            and '<audio preload="auto" src="' in mini_comps[0]["props"].get("value", "")
        )

        # 4. Real ui.create_ui() mounts #audio_notification as gr.HTML (not gr.Audio) even when opts.notification_audio=False
        modelloader.load_upscalers()
        extensions.list_extensions()
        scripts.load_scripts()
        sd_models.model_data.was_loaded_at_least_once = True
        sd_models.model_data.sd_model = None

        orig_opt = shared.opts.notification_audio
        try:
            shared.opts.notification_audio = False
            with mock.patch.object(ui, "data_path", data_dir), mock.patch.object(ui, "script_path", script_dir):
                demo_with = ui.create_ui()
            cfg_with = demo_with.get_config_file()
            notif_comps = [c for c in cfg_with["components"] if c.get("props", {}).get("elem_id") == "audio_notification"]

            empty_dir = os.path.join(tmp, "empty")
            os.makedirs(empty_dir)
            with mock.patch.object(ui, "data_path", empty_dir), mock.patch.object(ui, "script_path", empty_dir):
                demo_without = ui.create_ui()
            cfg_without = demo_without.get_config_file()
            absent_comps = [c for c in cfg_without["components"] if c.get("props", {}).get("elem_id") == "audio_notification"]
        finally:
            shared.opts.notification_audio = orig_opt

        checks["ui.create_ui() mounts #audio_notification as gr.HTML (visible='hidden') without gr.Audio when present, and omits when absent"] = (
            len(notif_comps) == 1
            and notif_comps[0]["type"] == "html"
            and notif_comps[0]["props"].get("visible") == "hidden"
            and notif_comps[0]["props"].get("value") == markup_spaces
            and len(absent_comps) == 0
        )

    # 5. javascript/notification.js syntax check + Node VM behavioral tests
    syntax_res = subprocess.run(["node", "--check", NOTIFICATION_JS], capture_output=True, text=True)
    checks["node --check javascript/notification.js passes"] = syntax_res.returncode == 0

    vm_res = subprocess.run(["node", "-e", NODE_JS_HARNESS, NOTIFICATION_JS], capture_output=True, text=True)
    checks["javascript/notification.js VM checks (volume, 0-mute, live toggle, per-tab, Notification, rejected play)"] = (
        vm_res.returncode == 0 and "NODE_NOTIFICATION_OK" in vm_res.stdout
    )
    if not checks["javascript/notification.js VM checks (volume, 0-mute, live toggle, per-tab, Notification, rejected play)"]:
        print("NODE VM STDOUT:", vm_res.stdout)
        print("NODE VM STDERR:", vm_res.stderr)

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
        importlib.import_module("modules.processing")
        checks = _run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_notification_audio():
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
