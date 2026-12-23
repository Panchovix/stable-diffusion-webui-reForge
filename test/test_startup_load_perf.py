import asyncio
import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
from gradio import helpers as gr_helpers
from gradio.state_holder import SessionState

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_skip(val):
    return isinstance(val, dict) and len(val) == 1 and val.get("__type__") == "update"


def _make_family_stub(cls_name, title=None, filename=None, shift=None, unet_extras=None):
    import comfy.model_sampling
    import comfy.supported_models
    from modules_forge import families

    cls = next(c for c in comfy.supported_models.models if c.__name__ == cls_name)
    fam = families.describe(cls)
    sampling = None
    if shift is not None:
        sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
        sampling.set_parameters(shift=shift, multiplier=1000)

    unet = types.SimpleNamespace(
        get_model_object=lambda k: sampling if k == "model_sampling" else None,
        model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace()),
    )
    if unet_extras:
        for k, v in unet_extras.items():
            setattr(unet, k, v)
    title = title or f"{cls_name}.safetensors [0]"
    filename = filename or f"/models/{cls_name}.safetensors"
    info = types.SimpleNamespace(title=title, name_for_extra=cls_name, filename=filename, family=fam)
    return types.SimpleNamespace(
        family=fam,
        sd_checkpoint_info=info,
        forge_objects=types.SimpleNamespace(unet=unet),
        forge_objects_original=types.SimpleNamespace(unet=unet),
    )


def _check_consolidated_helper():
    from modules import ui

    seen_reqs = []
    with gr.Blocks() as demo:
        inp_shared = gr.Textbox(value="init_in")
        st = gr.State(None)
        out_shared = gr.Dropdown(choices=["a", "b"], value="a")
        out_merge = gr.Slider(value=1.0, visible=False)
        out_only_a = gr.HTML(value="", visible=False)
        out_only_b = gr.Textbox(value="x")

        def hook_a(request, x):
            seen_reqs.append(("a", getattr(request, "session_hash", None), x))
            return [
                gr.update(value="b"),
                gr.update(visible=True),
                gr.update(value="<b>hi</b>", visible=True),
            ]

        def hook_b(x, prev_state):
            seen_reqs.append(("b", x, prev_state))
            return {
                st: {"seen": x},
                out_shared: gr.skip(),  # must NOT clobber hook_a's update!
                out_merge: gr.update(value=5.0),  # must merge with hook_a's visible=True!
                out_only_b: gr.skip(),
            }

        ui._register_consolidated_boot_load(
            demo,
            [
                {"fn": hook_a, "inputs": [inp_shared], "outputs": [out_shared, out_merge, out_only_a], "takes_request": True},
                {"fn": hook_b, "inputs": [inp_shared, st], "outputs": [st, out_shared, out_merge, out_only_b]},
            ],
            show_progress_on=out_only_a,
        )

    cfg = demo.get_config_file()
    load_deps = [d for d in cfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", []))]
    assert len(load_deps) == 1, load_deps
    dep = load_deps[0]
    # Deduplicated inputs & outputs
    assert len(dep["inputs"]) == len(set(dep["inputs"])) == 2
    assert len(dep["outputs"]) == len(set(dep["outputs"])) == 5
    assert dep["queue"] is False
    assert dep["show_progress"] == "hidden"
    assert dep["show_progress_on"] == [out_only_a._id]

    fn = demo.fns[dep["id"]].fn
    req = gr.Request(session_hash="sess_merge")
    inj, *_ = gr_helpers.special_args(fn, inputs=["val1", None], request=req)
    assert inj[0] is req and inj[1:] == ["val1", None]

    # Run via real Gradio 6 process_api
    async def _run():
        ss = SessionState(demo)
        res = await demo.process_api(block_fn=demo.fns[dep["id"]], inputs=["val1", None], state=ss, request=req)
        return res["data"], ss[st._id]

    data, saved_state = asyncio.run(_run())
    out_map = dict(zip(dep["outputs"], data))
    assert seen_reqs == [("a", "sess_merge", "val1"), ("b", "val1", None)], seen_reqs
    assert saved_state == {"seen": "val1"}
    assert out_map[out_shared._id].get("value") == "b"
    assert out_map[out_merge._id].get("visible") is True
    assert out_map[out_merge._id].get("value") == 5.0
    assert out_map[out_only_a._id].get("visible") is True
    assert _is_skip(out_map[out_only_b._id])

    # Direct 0-arg call must pad inputs safely without crashing
    res_zero = fn()
    assert isinstance(res_zero, list) and len(res_zero) == 5
    return True


def _check_consolidated_boot_hook_isolation():
    from modules import errors, ui

    with gr.Blocks() as demo:
        out_before = gr.Textbox(value="init_before")
        out_fail_only = gr.Textbox(value="init_fail")
        out_shared = gr.Slider(value=1.0, visible=False)
        out_after = gr.Textbox(value="init_after")

        def hook_before():
            return [gr.update(value="before_ok"), gr.update(visible=True)]

        def hook_boom():
            raise RuntimeError("boom in boot hook")

        def hook_partial_boom():
            yield gr.update(value="tainted")
            raise RuntimeError("boom mid merge")

        def hook_after():
            return [gr.update(value="after_ok"), gr.update(value=9.0)]

        ui._register_consolidated_boot_load(
            demo,
            [
                {"fn": hook_before, "inputs": [], "outputs": [out_before, out_shared]},
                {"fn": hook_boom, "inputs": [], "outputs": [out_fail_only, out_shared]},
                {"fn": hook_partial_boom, "inputs": [], "outputs": [out_shared, out_fail_only]},
                {"fn": hook_after, "inputs": [], "outputs": [out_after, out_shared]},
            ],
        )

    cfg = demo.get_config_file()
    load_dep = next(d for d in cfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", [])))
    displayed = []

    async def _run():
        ss = SessionState(demo)
        res = await demo.process_api(block_fn=demo.fns[load_dep["id"]], inputs=[], state=ss)
        return res["data"]

    with mock.patch.object(errors, "display", side_effect=lambda e, task, **kw: displayed.append((str(e), task))):
        data = asyncio.run(_run())

    out_map = dict(zip(load_dep["outputs"], data))
    assert out_map[out_before._id].get("value") == "before_ok"
    assert _is_skip(out_map[out_fail_only._id]), "failing hook's own output must remain gr.skip()"
    assert out_map[out_shared._id].get("visible") is True
    assert out_map[out_shared._id].get("value") == 9.0
    assert out_map[out_after._id].get("value") == "after_ok"
    assert len(displayed) == 2
    assert "boom in boot hook" in displayed[0][0] and "hook_boom" in displayed[0][1]
    assert "boom mid merge" in displayed[1][0] and "hook_partial_boom" in displayed[1][1]
    return True


def _check_extensions_lazy_select():
    from modules import extensions, ui_extensions

    ext_ui = ui_extensions.create_ui()
    ext_cfg = ext_ui.get_config_file()
    ext_loads = [d for d in ext_cfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", []))]
    assert ext_loads == [], f"ui_extensions.create_ui() must register zero ui.load deps, got {ext_loads}"

    backup_selects = [
        d for d in ext_cfg["dependencies"]
        if any(t[1] == "select" for t in d.get("targets", []))
        and ext_ui.fns[d["id"]].fn is ui_extensions.update_config_states_table
    ]
    assert len(backup_selects) == 1
    assert backup_selects[0]["queue"] is False
    assert backup_selects[0]["show_progress"] == "hidden"

    # Backup/Restore .select callback still renders valid table HTML
    backup_html = ext_ui.fns[backup_selects[0]["id"]].fn("Current")
    assert "Config Backup:" in backup_html and "config_state_webui" in backup_html
    assert hasattr(ext_ui, "extensions_table")
    return True


def _check_full_ui_and_family_controls():
    import torch
    from modules import extensions, modelloader, scripts, sd_models, shared, ui, ui_extensions, ui_media_tabs
    from modules_forge import anima38b, family_controls, mosstard, multigpu, user_presets

    modelloader.load_upscalers()
    extensions.list_extensions()
    scripts.load_scripts()
    sd_models.model_data.was_loaded_at_least_once = True
    sd_models.model_data.sd_model = None

    demo = ui.create_ui()
    cfg = demo.get_config_file()
    comp_ids = {c["id"] for c in cfg["components"]}
    missing = [cid for d in cfg["dependencies"] for cid in d.get("inputs", []) + d.get("outputs", []) if cid not in comp_ids]
    assert missing == [], f"Missing dependency IDs: {missing}"

    # 1. Exactly ONE backend demo.load RPC (JS-only canvas loaders have fn=None)
    all_loads = [d for d in cfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", []))]
    backend_loads = [d for d in all_loads if demo.fns.get(d["id"]) and demo.fns[d["id"]].fn is not None]
    assert len(backend_loads) == 1, f"Expected 1 backend demo.load, got {len(backend_loads)}"
    boot_dep = backend_loads[0]
    assert len(boot_dep["inputs"]) == len(set(boot_dep["inputs"]))
    assert len(boot_dep["outputs"]) == len(set(boot_dep["outputs"]))
    assert boot_dep["queue"] is False
    assert boot_dep["show_progress"] == "hidden"

    # 2. Extensions tab wired lazily via tab_extensions.select (NOT demo.load)
    ext_tab_id = next(c["id"] for c in cfg["components"] if c.get("props", {}).get("elem_id") == "tab_extensions")
    ext_table_id = next(c["id"] for c in cfg["components"] if c.get("props", {}).get("elem_id") == "extensions_installed_html")
    assert ext_table_id not in boot_dep["outputs"]
    ext_tab_selects = [
        d for d in cfg["dependencies"]
        if [ext_tab_id, "select"] in [list(t) for t in d.get("targets", [])]
        and ext_table_id in d.get("outputs", [])
    ]
    assert len(ext_tab_selects) == 1
    assert ext_tab_selects[0]["queue"] is False
    ext_html = demo.fns[ext_tab_selects[0]["id"]].fn()
    assert '<table id="extensions">' in ext_html

    # 3. Execute consolidated boot load via real Gradio 6 process_api with gr.Request
    boot_block_fn = demo.fns[boot_dep["id"]]
    init_inputs = [getattr(demo.blocks[cid], "value", None) for cid in boot_dep["inputs"]]
    req_a = gr.Request(session_hash="boot_sess_a")
    req_b = gr.Request(session_hash="boot_sess_b")

    async def _run_boot(req):
        ss = SessionState(demo)
        res = await demo.process_api(block_fn=boot_block_fn, inputs=list(init_inputs), state=ss, request=req)
        return res["data"], ss

    boot_data_a, ss_a = asyncio.run(_run_boot(req_a))
    # Verify >90% of outputs are gr.skip() on boot
    skipped_boot = sum(1 for x in boot_data_a if _is_skip(x))
    assert skipped_boot / len(boot_data_a) > 0.90, f"Expected >90% skipped on boot, got {skipped_boot}/{len(boot_data_a)}"
    # Verify memo.state was stored cleanly in SessionState
    saved_fc_state = ss_a[family_controls.memo.state._id]
    assert isinstance(saved_fc_state, dict) and saved_fc_state.get(family_controls._STATE_MARKER) is True
    # Verify img2img_image_cfg_scale stayed skipped (preserving visible='hidden')
    img_cfg_id = next(c["id"] for c in cfg["components"] if c.get("props", {}).get("elem_id") == "img2img_image_cfg_scale")
    assert _is_skip(boot_data_a[boot_dep["outputs"].index(img_cfg_id)])

    # Verify gr.Request forwarding into ui_settings._on_demo_load across two distinct sessions
    ckpt_id = next((c["id"] for c in cfg["components"] if c.get("props", {}).get("elem_id") == "setting_sd_model_checkpoint"), None)
    if ckpt_id is not None and ckpt_id in boot_dep["outputs"]:
        ckpt_idx = boot_dep["outputs"].index(ckpt_id)
        orig_ckpt = shared.opts.data.get("sd_model_checkpoint")
        try:
            shared.opts.data["sd_model_checkpoint"] = "changed_for_session_test.safetensors"
            out_a2 = boot_block_fn.fn(req_a, *init_inputs)
            out_a3 = boot_block_fn.fn(req_a, *init_inputs)
            out_b1 = boot_block_fn.fn(req_b, *init_inputs)
            assert out_a2[ckpt_idx].get("value") == "changed_for_session_test.safetensors"
            assert _is_skip(out_a3[ckpt_idx]), "Same session already synced must skip"
            assert out_b1[ckpt_idx].get("value") == "changed_for_session_test.safetensors", "Fresh session B must receive changed value"
        finally:
            if orig_ckpt is None:
                shared.opts.data.pop("sd_model_checkpoint", None)
            else:
                shared.opts.data["sd_model_checkpoint"] = orig_ckpt

    # 4. family_controls.refresh_ui() diffing across full family transitions
    txt_tab = family_controls.tabs["txt2img"]
    vid_tab = family_controls.tabs["video"]
    aud_tab = family_controls.tabs["audio"]
    txt_c = txt_tab.controls
    vid_c = vid_tab.controls
    aud_c = aud_tab.controls

    def _watched_vals(overrides=None):
        overrides = overrides or {}
        return [overrides.get(comp, getattr(comp, "value", None)) for comp in family_controls.watched]

    # (a) Initial no-model boot: >95% skipped, second call with same state skips 100% of non-state outputs
    sd_models.model_data.sd_model = None
    out_boot = family_controls.refresh_ui(None, *_watched_vals())
    non_state_boot = [v for k, v in out_boot.items() if k is not family_controls.memo.state]
    boot_skip_count = sum(1 for v in non_state_boot if _is_skip(v))
    assert boot_skip_count / len(non_state_boot) > 0.90, f"boot skips={boot_skip_count}/{len(non_state_boot)}"
    assert _is_skip(out_boot[txt_c.accordion])
    assert _is_skip(out_boot[txt_c.video])
    assert _is_skip(out_boot[txt_c.audio])
    assert _is_skip(out_boot[txt_c.shift])

    st1 = out_boot[family_controls.memo.state]
    out_repeat = family_controls.refresh_ui(st1, *_watched_vals())
    assert all(_is_skip(v) for k, v in out_repeat.items() if k is not family_controls.memo.state), "Repeat no-op must skip all non-state outputs"

    # (b) No-model -> Anima (flow shift=3.0)
    anima1 = _make_family_stub("Anima", title="anima_v1.safetensors [1]", filename="/m/anima_v1.safetensors", shift=3.0)
    sd_models.model_data.sd_model = anima1
    with mock.patch.object(anima38b, "find_adapters", return_value={}):
        out_anima = family_controls.refresh_ui(st1, *_watched_vals())
    assert out_anima[txt_c.accordion].get("visible") is True
    assert out_anima[txt_c.accordion].get("label") == "Anima"
    assert out_anima[txt_c.shift].get("visible") is True
    assert out_anima[txt_c.shift].get("label") == "Shift (flow)"
    assert out_anima[txt_c.shift].get("value") == 3.0
    assert out_anima[txt_c.defaults].get("visible") is True
    assert _is_skip(out_anima[txt_tab.seed_extra])
    with mock.patch.object(anima38b, "find_adapters", return_value={}):
        assert family_controls.refresh(st1, *_watched_vals())[txt_tab.seed_extra].get("visible") is True
    assert _is_skip(out_anima[txt_c.video])
    assert _is_skip(out_anima[txt_c.audio])
    assert _is_skip(out_anima[txt_c.mosstard_source])
    # Switching to another Anima checkpoint with same shift=3.0 must STILL emit shift value reset (user may have dragged slider)
    st_anima = out_anima[family_controls.memo.state]
    anima2 = _make_family_stub("Anima", title="anima_v2.safetensors [2]", filename="/m/anima_v2.safetensors", shift=3.0)
    sd_models.model_data.sd_model = anima2
    with mock.patch.object(anima38b, "find_adapters", return_value={}):
        out_anima2 = family_controls.refresh_ui(st_anima, *_watched_vals())
    assert out_anima2[txt_c.shift].get("value") == 3.0, "Checkpoint switch must still reset visible slider value"
    assert _is_skip(out_anima2[txt_c.video]) and _is_skip(out_anima2[txt_c.audio])

    # Accordion mode transitions Open -> Collapsed -> Hidden -> Open
    st_acc = out_anima2[family_controls.memo.state]
    with mock.patch.dict(shared.opts.data, {"family_accordion_state": "Collapsed"}):
        with mock.patch.object(anima38b, "find_adapters", return_value={}):
            out_coll = family_controls.refresh_ui(st_acc, *_watched_vals())
    assert out_coll[txt_c.accordion].get("open") is False
    assert out_coll[txt_c.accordion].get("visible") is True
    with mock.patch.dict(shared.opts.data, {"family_accordion_state": "Hidden"}):
        with mock.patch.object(anima38b, "find_adapters", return_value={}):
            out_hid = family_controls.refresh_ui(out_coll[family_controls.memo.state], *_watched_vals())
    assert out_hid[txt_c.accordion].get("visible") is False
    with mock.patch.dict(shared.opts.data, {"family_accordion_state": "Open"}):
        with mock.patch.object(anima38b, "find_adapters", return_value={}):
            out_open = family_controls.refresh_ui(out_hid[family_controls.memo.state], *_watched_vals())
    assert out_open[txt_c.accordion].get("visible") is True
    assert out_open[txt_c.accordion].get("open") is True

    # (c) Anima -> MOSS-TARD (MOSSImage with bundled mosstard)
    moss = _make_family_stub("MOSSImage", title="mosstard_v1.safetensors [3]", filename="/m/mosstard_v1.safetensors", shift=5.0)
    sd_models.model_data.sd_model = moss
    with mock.patch.object(mosstard, "has_bundled_mosstard", return_value=True), \
            mock.patch.object(mosstard, "find_engram_tables", return_value={}):
        out_moss = family_controls.refresh_ui(out_open[family_controls.memo.state], *_watched_vals())
    assert out_moss[txt_c.mosstard_source].get("visible") is True
    assert out_moss[txt_c.mosstard_source].get("value") == "Automatic"
    assert out_moss[txt_c.mosstard_search_box].get("visible") is True
    assert out_moss[txt_c.variant].get("visible") is True
    assert out_moss[txt_c.variant].get("value") == "Embeddings (artists)"
    assert _is_skip(out_moss[txt_c.audio])

    # (d) MOSS-TARD -> ACE-Step 1.5 (Audio)
    ace = _make_family_stub("ACEStep15", title="acestep15.safetensors [4]", filename="/m/acestep15.safetensors", shift=1.0)
    sd_models.model_data.sd_model = ace
    out_ace = family_controls.refresh_ui(out_moss[family_controls.memo.state], *_watched_vals())
    assert out_ace[txt_c.mosstard_source].get("visible") is False
    assert out_ace[txt_c.mosstard_search_box].get("visible") is False
    assert out_ace[txt_c.audio].get("visible") is True
    assert out_ace[txt_tab.width].get("visible") is False
    assert out_ace[txt_tab.height].get("visible") is False
    assert out_ace[aud_c.audio].get("visible") is True
    assert out_ace[aud_c.music].get("visible") is True

    # (e) ACE-Step 1.5 -> MiniMaxH3 (Video) -> SDXL (None/classic)
    mm = _make_family_stub("MiniMaxH3", title="minimax.safetensors [5]", filename="/m/minimax.safetensors", shift=1.0)
    sd_models.model_data.sd_model = mm
    out_mm = family_controls.refresh_ui(out_ace[family_controls.memo.state], *_watched_vals())
    assert out_mm[txt_c.audio].get("visible") is False
    assert out_mm[aud_c.audio].get("visible") is False
    assert out_mm[aud_c.music].get("visible") is False
    assert out_mm[txt_tab.width].get("visible") is True
    assert out_mm[txt_c.video].get("visible") is True
    assert out_mm[vid_c.video].get("visible") is True
    assert out_mm[vid_c.frames].get("step") == 17 and out_mm[vid_c.frames].get("value") == 124
    assert out_mm[vid_c.video_mode].get("choices") == ["Text", "Image", "First & last frame"]

    # Switch MiniMaxH3 -> SDXL (classic): video & mode boxes MUST hide (even if user opened a mode box out-of-band)
    sdxl = types.SimpleNamespace(
        family=None,
        sd_checkpoint_info=types.SimpleNamespace(title="sdxl.safetensors [6]", filename="/m/sdxl.safetensors"),
    )
    sd_models.model_data.sd_model = sdxl
    out_sdxl = family_controls.refresh_ui(out_mm[family_controls.memo.state], *_watched_vals({vid_c.video_mode: "Image"}))
    assert out_sdxl[txt_c.video].get("visible") is False
    assert out_sdxl[vid_c.video].get("visible") is False
    assert out_sdxl[vid_c.video_mode_boxes["first_frame"]].get("visible") is False
    assert out_sdxl[txt_c.accordion].get("visible") is False
    assert out_sdxl[txt_c.defaults].get("visible") is False
    assert _is_skip(out_sdxl[txt_tab.seed_extra])
    for comp in family_controls.clip_options.values():
        assert out_sdxl[comp].get("interactive") is True

    # (f) Legacy non-dict `previous` key stays safe in refresh_ui and default refresh() remains full-update
    out_legacy = family_controls.refresh_ui("legacy_title.safetensors", *_watched_vals())
    assert out_legacy[txt_c.accordion].get("visible") is False
    assert isinstance(out_legacy[family_controls.memo.state], dict) and out_legacy[family_controls.memo.state].get(family_controls._STATE_MARKER) is True
    out_full = family_controls.refresh(None, *_watched_vals())
    assert out_full[txt_c.accordion].get("visible") is False
    assert out_full[txt_c.video].get("visible") is False
    assert out_full[txt_tab.seed_extra].get("visible") is True

    # 5. GPU environment (`multigpu.has_gpu() == True`) ALSO consolidates into ONE single backend demo.load!
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[torch.device("cuda", 0)]):
        scripts.load_scripts()
        demo_gpu = ui.create_ui()
    cfg_gpu = demo_gpu.get_config_file()
    gpu_comp_ids = {c["id"] for c in cfg_gpu["components"]}
    gpu_missing = [cid for d in cfg_gpu["dependencies"] for cid in d.get("inputs", []) + d.get("outputs", []) if cid not in gpu_comp_ids]
    assert gpu_missing == [], f"GPU demo missing IDs: {gpu_missing}"
    gpu_backend_loads = [
        d for d in cfg_gpu["dependencies"]
        if any(t[1] == "load" for t in d.get("targets", []))
        and demo_gpu.fns.get(d["id"]) and demo_gpu.fns[d["id"]].fn is not None
    ]
    assert len(gpu_backend_loads) == 1, f"Expected 1 backend demo.load with MultiGPU enabled, got {len(gpu_backend_loads)}"
    assert multigpu._quick_bar_accordion._id in gpu_backend_loads[0]["outputs"]

    # 6. Standalone backwards compatibility when bind_settings / bind_demo called without load_hooks
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[torch.device("cuda", 0)]):
        with gr.Blocks() as standalone_demo:
            txt_set = gr.Textbox(value="{}", visible=False)
            m_status = gr.HTML("")
            m_show = gr.Checkbox(value=False)
            fake_s = types.SimpleNamespace(
                quicksettings_names={},
                text_settings=txt_set,
                component_dict={"multigpu_status": m_status, "multigpu_show_bar": m_show},
                run_settings_single=lambda v, key=None: (v, "{}"),
            )
            multigpu.create_quick_bar(fake_s)
            multigpu.bind_demo(standalone_demo, fake_s)
        scfg = standalone_demo.get_config_file()
        sloads = [d for d in scfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", []))]
        assert len(sloads) == 1

    sd_models.model_data.sd_model = None
    return True


def run_checks():
    checks = {
        "consolidated boot helper deduplicates inputs/outputs, merges overlapping updates, and forwards gr.Request": _check_consolidated_helper(),
        "consolidated boot helper isolates failing hooks without aborting sibling hooks": _check_consolidated_boot_hook_isolation(),
        "ui_extensions registers zero ui.load handlers and loads Backup/Restore via lazy .select": _check_extensions_lazy_select(),
        "full ui.create_ui consolidates to 1 backend demo.load, lazy-loads Extensions, and skips >90% unchanged family_controls outputs across transitions": _check_full_ui_and_family_controls(),
    }
    return checks


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_startup_load_perf():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
