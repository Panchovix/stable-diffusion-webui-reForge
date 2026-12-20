import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import types
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bootstrap_cpu(data_dir):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data_dir]
    from modules_forge import bootstrap
    bootstrap.initialize()
    from modules import shared_init
    shared_init.initialize()
    import modules.processing  # noqa: F401


def _check_empty_checkpoint_setting():
    import importlib.util

    path = os.path.join(ROOT, "extensions-builtin", "extra-options-section", "scripts", "extra_options_section.py")
    spec = importlib.util.spec_from_file_location("extra_options_during_generation", path)
    module = importlib.util.module_from_spec(spec)
    from modules import shared
    with mock.patch.dict(shared.options_templates, {}):
        spec.loader.exec_module(module)
    script = module.ExtraOptionsSection()
    script.setting_names = ["sd_model_checkpoint", "sd_vae", "CLIP_stop_at_last_layers", "tiling"]
    for blank in (None, "", " "):
        p = types.SimpleNamespace(override_settings={})
        script.before_process(p, blank, "None", 0, False)
        assert p.override_settings == {"sd_vae": "None", "CLIP_stop_at_last_layers": 0, "tiling": False}
    p = types.SimpleNamespace(override_settings={})
    script.before_process(p, "selected.safetensors")
    script.before_process(p, "other.safetensors")
    assert p.override_settings == {"sd_model_checkpoint": "selected.safetensors"}


def _check_update_token_counter_tooltip_and_models():
    from modules import sd_models, shared, ui

    orig_model = sd_models.model_data.sd_model
    orig_styles = shared.prompt_styles
    try:
        sd_models.model_data.sd_model = None
        html_no_model = ui.update_token_counter("1girl, blonde hair", 20, [])
        assert "?/?" in html_no_model
        assert "No model loaded yet" in html_no_model

        sd_models.model_data.sd_model = types.SimpleNamespace(cond_stage_model=None)
        html_no_cond = ui.update_token_counter("1girl, blonde hair", 20, [])
        assert "?/?" in html_no_cond
        assert "title=" in html_no_cond

        class ClassicCondStage:
            def process_texts(self, texts):
                return texts, 12

            def get_target_prompt_token_count(self, token_count):
                return 75

        sd_models.model_data.sd_model = types.SimpleNamespace(cond_stage_model=ClassicCondStage())
        selected = types.SimpleNamespace(filename="selected.safetensors")
        with mock.patch.object(sd_models, "get_closet_checkpoint_match", return_value=selected):
            sd_models.model_data.sd_model.sd_checkpoint_info = types.SimpleNamespace(filename="previous.safetensors")
            assert "?/?" in ui.update_token_counter("test", 20, [])
            sd_models.model_data.sd_model.sd_checkpoint_info = selected
            html_classic = ui.update_token_counter("1girl, blonde hair", 20, [])
        assert html_classic == "<span class='gr-box gr-text-input'>12/75</span>"

        class NativeCondStage:
            def tokenize(self, text):
                return {"qwen3": [list(range(25))]}

        sd_models.model_data.sd_model = types.SimpleNamespace(cond_stage_model=NativeCondStage())
        sd_models.model_data.sd_model.sd_checkpoint_info = selected
        with mock.patch.object(sd_models, "get_closet_checkpoint_match", return_value=selected):
            html_native = ui.update_token_counter("REFORGE 4.6", 12, [])
        assert html_native == "<span class='gr-box gr-text-input'>25</span>"
    finally:
        sd_models.model_data.sd_model = orig_model
        shared.prompt_styles = orig_styles


def _check_token_counter_bindings_and_js():
    ui_path = os.path.join(ROOT, "modules", "ui.py")
    media_path = os.path.join(ROOT, "modules", "ui_media_tabs.py")
    js_path = os.path.join(ROOT, "javascript", "token-counters.js")

    with open(ui_path, encoding="utf-8") as fh:
        ui_src = fh.read()
    with open(media_path, encoding="utf-8") as fh:
        media_src = fh.read()
    with open(js_path, encoding="utf-8") as fh:
        js_src = fh.read()

    assert 'model_trigger.change(fn=None, _js="recalculate_all_prompt_tokens", inputs=None, outputs=None, show_progress=False)' in ui_src

    ui_token_lines = [line for line in ui_src.splitlines() if "toprow.token_button.click" in line or "toprow.negative_token_button.click" in line]
    assert len(ui_token_lines) == 4
    assert all('show_progress="hidden"' in line for line in ui_token_lines)

    media_token_lines = [line for line in media_src.splitlines() if "toprow.token_button.click" in line or "toprow.negative_token_button.click" in line]
    assert len(media_token_lines) == 2
    assert all('show_progress="hidden"' in line for line in media_token_lines)

    assert "function recalculate_all_prompt_tokens()" in js_src
    assert "function recalculate_unknown_prompt_tokens()" in js_src

    ui_js_path = os.path.join(ROOT, "javascript", "ui.js")
    node_bin = shutil.which("node")
    if node_bin:
        js_harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const tcCode = fs.readFileSync(process.argv[1], "utf8");
const uiCode = fs.readFileSync(process.argv[2], "utf8");
const clicked = [];
const elements = {
    txt2img_token_counter: { classList: { contains: (c) => c === "token-counter-visible" }, textContent: "?/?" },
    txt2img_negative_token_counter: { classList: { contains: (c) => c === "token-counter-visible" }, textContent: "0/75" },
    video_token_counter: { classList: { contains: (c) => c === "token-counter-visible" }, textContent: "0/75" },
    video_negative_token_counter: { classList: { contains: () => false }, textContent: "?/?" },
    txt2img_token_button: { click: () => clicked.push("txt2img_pos") },
    txt2img_negative_token_button: { click: () => clicked.push("txt2img_neg") },
    video_token_button: { click: () => clicked.push("video_pos") },
    video_negative_token_button: { click: () => clicked.push("video_neg") },
    txt2img_gallery_container: {},
    txt2img_gallery: {},
};
const queries = {
    "#video_prompt > label > textarea": { value: "cinematic rain" },
};
let lastAtEnd = null;
const ctx = {
    generationTabs: ["txt2img", "img2img", "video", "audio"],
    gradioApp: () => ({
        getElementById: (id) => elements[id] || null,
        querySelector: (sel) => queries[sel] || null,
    }),
    onUiLoaded: () => {},
    onUiUpdate: () => {},
    onAfterUiUpdate: () => {},
    onUiTabChange: () => {},
    onOptionsChanged: () => {},
    onElementMounted: () => {},
    onEdit: () => () => {},
    localGet: () => null,
    localSet: () => {},
    localRemove: () => {},
    randomId: () => "task(test)",
    create_submit_args: (args) => Array.from(args),
    requestProgress: (_id, _c, _g, atEnd) => { lastAtEnd = atEnd; },
    document: { addEventListener: () => {} },
    navigator: {},
    setTimeout: () => 0,
    clearTimeout: () => {},
    opts: { disable_token_counters: false },
};
ctx.window = ctx;
vm.runInNewContext(tcCode, ctx);
vm.runInNewContext(uiCode, ctx);
ctx.recalculate_all_prompt_tokens();
assert.deepStrictEqual(clicked, ["txt2img_pos", "video_pos"]);

// After deferred generation finishes, submit_tab atEnd refreshes only visible "?/?" counters
clicked.length = 0;
ctx.submit_tab("txt2img", ["", "prompt"], 4);
assert.strictEqual(typeof lastAtEnd, "function");
lastAtEnd();
assert.deepStrictEqual(clicked, ["txt2img_pos"]);

// Once counts are known, subsequent generation triggers zero extra token-counter RPCs
clicked.length = 0;
elements.txt2img_token_counter.textContent = "3/75";
ctx.submit_tab("txt2img", ["", "prompt"], 4);
lastAtEnd();
assert.deepStrictEqual(clicked, []);

// Disabled counters (no token-counter-visible class) trigger zero clicks even if text is "?/?"
clicked.length = 0;
elements.txt2img_token_counter.textContent = "?/?";
elements.txt2img_token_counter.classList = { contains: () => false };
ctx.submit_tab("txt2img", ["", "prompt"], 4);
lastAtEnd();
assert.deepStrictEqual(clicked, []);
"""
        res = subprocess.run([node_bin, "-e", js_harness, js_path, ui_js_path], capture_output=True, text=True, check=True)
        assert res.returncode == 0
    else:
        print("SKIP (1 JS harness check omitted): node not found in PATH")


def _check_alter_sampler_resolves_dynamic_scheduler():
    from modules import sd_schedulers
    from modules_forge import forge_alter_samplers, schedulers_extra

    sentinel = torch.tensor([10.0, 5.0, 0.0], dtype=torch.float32)

    def custom_dyn_scheduler(model_sampling, steps):
        return sentinel.clone()

    fake_ms = types.SimpleNamespace(
        sigma_min=torch.tensor(0.03),
        sigma_max=torch.tensor(14.6),
        sigmas=torch.linspace(0.03, 14.6, 1000),
    )
    fake_unet = types.SimpleNamespace(
        load_device=torch.device("cpu"),
        get_model_object=lambda name: fake_ms if name == "model_sampling" else None,
    )
    fake_model = types.SimpleNamespace(
        is_sdxl=False,
        forge_objects=types.SimpleNamespace(unet=fake_unet),
    )

    dummy = object.__new__(forge_alter_samplers.AlterSampler)
    dummy.config = None
    dummy.sampler_name = "res_multistep"
    dummy.scheduler_name = "Test Dynamic Sched"
    dummy.model = fake_model
    dummy.unet = fake_unet

    sched_obj = sd_schedulers.Scheduler("test_dynamic_sched", "Test Dynamic Sched", custom_dyn_scheduler, need_inner_model=True)
    with mock.patch.dict(schedulers_extra.SCHEDULER_HANDLERS, {"test_dynamic_sched": schedulers_extra.SchedulerHandler(custom_dyn_scheduler)}, clear=False), \
         mock.patch.dict(sd_schedulers.schedulers_map, {"test_dynamic_sched": sched_obj, "Test Dynamic Sched": sched_obj}, clear=False), \
         mock.patch.object(sd_schedulers, "schedulers", [*sd_schedulers.schedulers, sched_obj]), \
         mock.patch.object(forge_alter_samplers, "table_model_sampling", lambda ms: ms):
        out = dummy.get_sigmas(None, 2)
    assert torch.allclose(out, sentinel)


def main():
    checks = (
        ("empty checkpoint in Settings in UI", _check_empty_checkpoint_setting),
        ("_check_update_token_counter_tooltip_and_models", _check_update_token_counter_tooltip_and_models),
        ("_check_token_counter_bindings_and_js", _check_token_counter_bindings_and_js),
        ("_check_alter_sampler_resolves_dynamic_scheduler", _check_alter_sampler_resolves_dynamic_scheduler),
    )
    results = {}
    with tempfile.TemporaryDirectory() as data:
        _bootstrap_cpu(data)
        for name, fn in checks:
            try:
                fn()
                results[name] = (True, None)
            except Exception as exc:
                results[name] = (False, f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
    for name, (ok, err) in results.items():
        if ok:
            print(f"ok    {name}")
        else:
            print(f"FAIL  {name} ({err})")
    failed = sum(not ok for ok, _ in results.values())
    if failed:
        print(f"test_token_counter_ux: FAILED ({failed}/{len(results)})")
        return 1
    print("test_token_counter_ux: ALL PASSED")
    return 0


def test_token_counter_ux():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
