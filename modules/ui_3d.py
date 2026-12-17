"""Standalone Extras-style 3D & Multi-view tab UI (isolated from ScriptRunner / #3d_prompt / #3d_extra_tabs)."""

from __future__ import annotations

import html
import json
import traceback

import gradio as gr

from modules import call_queue, model_dirs, sd_samplers, sd_schedulers, shared, util
import modules.infotext_utils as parameters_copypaste
from modules.ui_common import folder_symbol, refresh_symbol
from modules.ui_components import ResizeHandleRow, ToolButton
from modules_forge import mesh_export, three_d_tools


_PIPELINE_CHOICES = [
    ("Hunyuan3D", "hunyuan3d"),
    ("TRELLIS.2", "trellis2"),
    ("Tripo Splat", "triposplat"),
    ("SV3D", "sv3d"),
]


def _normalize_pipeline(pipeline: str | None) -> str:
    low = (pipeline or "hunyuan3d").strip().lower().replace(".", "").replace(" ", "")
    if "trellis" in low:
        return "trellis2"
    if "tripo" in low or "splat" in low:
        return "triposplat"
    if "sv3d" in low:
        return "sv3d"
    return "hunyuan3d"


def _model_choices(pipeline: str) -> list[str]:
    tool = _normalize_pipeline(pipeline)
    models = [name for name, _ in three_d_tools.list_3d_models(tool)]
    return ["Automatic", *models]


def run_3d_webui(
    pipeline,
    model_name,
    image,
    mask,
    view_left,
    view_back,
    view_right,
    auto_rmbg,
    steps,
    cfg,
    seed,
    sampler_name,
    scheduler,
    octree_res,
    threshold,
    algorithm,
    trellis_res,
    generate_texture,
    num_gaussians,
    erode_radius,
    sv3d_width,
    sv3d_height,
    sv3d_frames,
    sv3d_elevation,
    sv3d_min_cfg,
    sv3d_fps,
):
    if image is None:
        return (
            gr.update(),
            gr.update(visible=False),
            gr.update(visible=False),
            None,
            "<div class='error'>Upload or send a source image first.</div>",
            "",
        )

    tool = _normalize_pipeline(pipeline)
    req_model = None if not model_name or model_name == "Automatic" else str(model_name)
    try:
        if tool == "hunyuan3d":
            views = {k: v for k, v in (("left", view_left), ("back", view_back), ("right", view_right)) if v is not None}
            out_path, _, preview_pil, info = three_d_tools.run_hunyuan3d(
                image,
                model_path=req_model,
                views=views or None,
                octree_resolution=int(octree_res),
                threshold=float(threshold),
                algorithm=str(algorithm),
                steps=int(steps),
                cfg=float(cfg),
                sampler_name=str(sampler_name or "euler"),
                scheduler=str(scheduler or "simple"),
                seed=int(seed),
                auto_remove_bg=bool(auto_rmbg),
            )
            return (
                gr.update(value=out_path, visible=True),
                gr.update(value=None, visible=False),
                gr.update(value=preview_pil, visible=False),
                [out_path],
                f"<pre>{html.escape(json.dumps(info, indent=2))}</pre>",
                "",
            )
        if tool == "trellis2":
            out_path, _, preview_pil, info = three_d_tools.run_trellis2(
                image,
                mask=mask,
                model_path=req_model,
                resolution=int(trellis_res),
                generate_texture=bool(generate_texture),
                steps=int(steps),
                cfg=float(cfg),
                sampler_name=str(sampler_name or "euler"),
                scheduler=str(scheduler or "simple"),
                seed=int(seed),
                auto_remove_bg=bool(auto_rmbg),
            )
            return (
                gr.update(value=out_path, visible=True),
                gr.update(value=None, visible=False),
                gr.update(value=preview_pil, visible=False),
                [out_path],
                f"<pre>{html.escape(json.dumps(info, indent=2))}</pre>",
                "",
            )
        if tool == "triposplat":
            out_path, _, preview_pil, info = three_d_tools.run_triposplat(
                image,
                mask=mask,
                model_path=req_model,
                erode_radius=int(erode_radius),
                num_gaussians=int(num_gaussians),
                steps=int(steps),
                cfg=float(cfg),
                sampler_name=str(sampler_name or "euler"),
                scheduler=str(scheduler or "simple"),
                seed=int(seed),
                auto_remove_bg=bool(auto_rmbg),
            )
            return (
                gr.update(value=out_path, visible=True),
                gr.update(value=None, visible=False),
                gr.update(value=preview_pil, visible=preview_pil is not None),
                [out_path],
                f"<pre>{html.escape(json.dumps(info, indent=2))}</pre>",
                "",
            )

        out_path, _, preview_pil, info = three_d_tools.run_sv3d(
            image,
            model_path=req_model,
            width=int(sv3d_width),
            height=int(sv3d_height),
            video_frames=int(sv3d_frames),
            elevation=float(sv3d_elevation),
            min_cfg=float(sv3d_min_cfg),
            fps=float(sv3d_fps),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=str(sampler_name or "euler"),
            scheduler=str(scheduler or "karras"),
            seed=int(seed),
        )
        return (
            gr.update(value=None, visible=False),
            gr.update(value=out_path, visible=True),
            gr.update(value=preview_pil, visible=preview_pil is not None),
            [out_path],
            f"<pre>{html.escape(json.dumps(info, indent=2))}</pre>",
            "",
        )
    except Exception as exc:
        traceback.print_exc()
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            None,
            f"<div class='error'>{html.escape(f'{type(exc).__name__}: {exc}')}</div>",
            "",
        )


def _build_sampler_choices() -> list[str]:
    import comfy.samplers

    choices: list[str] = ["Euler"]
    seen = {"euler"}
    pool = list(getattr(sd_samplers, "visible_samplers", lambda: ())() or getattr(sd_samplers, "samplers", ()) or ())
    for s in pool:
        mapped = three_d_tools._map_comfy_sampler(getattr(s, "name", None))
        if mapped and mapped not in seen:
            seen.add(mapped)
            choices.append(s.name)
    if len(choices) == 1:
        for name in comfy.samplers.KSampler.SAMPLERS:
            if name not in seen:
                seen.add(name)
                choices.append(name)
    return choices


def _build_scheduler_choices() -> list[str]:
    import comfy.samplers

    choices: list[str] = ["Simple"]
    seen = {"simple"}
    for s in getattr(sd_schedulers, "schedulers", ()) or ():
        if getattr(s, "name", "").lower() == "automatic":
            continue
        mapped = three_d_tools._map_comfy_scheduler(getattr(s, "name", None) or getattr(s, "label", None))
        if mapped and mapped not in seen:
            seen.add(mapped)
            choices.append(getattr(s, "label", None) or mapped)
    if len(choices) == 1:
        for name in comfy.samplers.KSampler.SCHEDULERS:
            if name not in seen:
                seen.add(name)
                choices.append(name)
    return choices


def create_ui() -> gr.Blocks:
    sampler_choices = _build_sampler_choices()
    scheduler_choices = _build_scheduler_choices()
    init_models = _model_choices("hunyuan3d")

    with gr.Blocks(analytics_enabled=False) as threed_interface:
        with ResizeHandleRow(equal_height=False, variant="compact"):
            with gr.Column(variant="compact", elem_id="threed_settings"):
                input_image = gr.Image(
                    label="Source Image",
                    source="upload",
                    interactive=True,
                    type="pil",
                    image_mode="RGBA",
                    elem_id="threed_image",
                    height=260,
                )

                with gr.Accordion("Additional views / mask (optional)", open=False, elem_id="threed_extra_views"):
                    mask_image = gr.Image(label="Foreground Mask", source="upload", interactive=True, type="pil", elem_id="threed_mask", height=160)
                    with gr.Row():
                        view_left = gr.Image(label="Left View", source="upload", interactive=True, type="pil", image_mode="RGBA", elem_id="threed_view_left", height=140)
                        view_back = gr.Image(label="Back View", source="upload", interactive=True, type="pil", image_mode="RGBA", elem_id="threed_view_back", height=140)
                        view_right = gr.Image(label="Right View", source="upload", interactive=True, type="pil", image_mode="RGBA", elem_id="threed_view_right", height=140)

                pipeline = gr.Radio(
                    choices=_PIPELINE_CHOICES,
                    value="hunyuan3d",
                    label="3D Pipeline",
                    elem_id="threed_pipeline",
                )
                with gr.Row():
                    model_dropdown = gr.Dropdown(
                        label="3D Model",
                        choices=init_models,
                        value=init_models[0],
                        elem_id="threed_model",
                        scale=4,
                    )
                    model_refresh_btn = ToolButton(value=refresh_symbol, elem_id="threed_model_refresh", tooltip="Refresh 3D models")

                auto_rmbg = gr.Checkbox(label="Auto remove background (BiRefNet fallback)", value=True, elem_id="threed_auto_rmbg")

                with gr.Row():
                    steps = gr.Slider(minimum=1, maximum=100, step=1, value=25, label="Steps", elem_id="threed_steps")
                    cfg = gr.Slider(minimum=0.0, maximum=20.0, step=0.1, value=5.5, label="CFG Scale", elem_id="threed_cfg")
                    seed = gr.Number(value=42, precision=0, label="Seed", elem_id="threed_seed")
                with gr.Row():
                    sampler_name = gr.Dropdown(choices=sampler_choices, value=sampler_choices[0], label="Sampler", elem_id="threed_sampler")
                    scheduler = gr.Dropdown(choices=scheduler_choices, value=scheduler_choices[0], label="Scheduler", elem_id="threed_scheduler")

                with gr.Group(visible=True, elem_id="threed_hunyuan_group") as hy_group:
                    with gr.Row():
                        octree_res = gr.Slider(minimum=64, maximum=512, step=32, value=256, label="Octree Resolution", elem_id="threed_octree_res")
                        threshold = gr.Slider(minimum=0.0, maximum=1.0, step=0.05, value=0.6, label="Surface Threshold", elem_id="threed_threshold")
                    algorithm = gr.Radio(choices=["surface net", "basic"], value="surface net", label="Mesh Algorithm", elem_id="threed_algorithm")

                with gr.Group(visible=False, elem_id="threed_trellis_group") as tr_group:
                    with gr.Row():
                        trellis_res = gr.Radio(choices=["512", "1024"], value="512", label="Voxel Resolution", elem_id="threed_trellis_res")
                        generate_texture = gr.Checkbox(label="Generate vertex PBR texture", value=True, elem_id="threed_generate_texture")

                with gr.Group(visible=False, elem_id="threed_splat_group") as sp_group:
                    with gr.Row():
                        num_gaussians = gr.Slider(minimum=32768, maximum=524288, step=32768, value=262144, label="Num Gaussians", elem_id="threed_num_gaussians")
                        erode_radius = gr.Slider(minimum=0, maximum=8, step=1, value=1, label="Mask Erode Radius", elem_id="threed_erode_radius")

                with gr.Group(visible=False, elem_id="threed_sv3d_group") as sv_group:
                    with gr.Row():
                        sv3d_width = gr.Slider(minimum=256, maximum=1024, step=64, value=576, label="Orbit Width", elem_id="threed_sv3d_width")
                        sv3d_height = gr.Slider(minimum=256, maximum=1024, step=64, value=576, label="Orbit Height", elem_id="threed_sv3d_height")
                    with gr.Row():
                        sv3d_frames = gr.Slider(minimum=2, maximum=48, step=1, value=21, label="Orbit Frames", elem_id="threed_sv3d_frames")
                        sv3d_elevation = gr.Slider(minimum=-90.0, maximum=90.0, step=1.0, value=0.0, label="Elevation (deg)", elem_id="threed_sv3d_elevation")
                    with gr.Row():
                        sv3d_min_cfg = gr.Slider(minimum=0.0, maximum=15.0, step=0.1, value=1.0, label="Min CFG", elem_id="threed_sv3d_min_cfg")
                        sv3d_fps = gr.Slider(minimum=1.0, maximum=30.0, step=1.0, value=7.0, label="FPS", elem_id="threed_sv3d_fps")

            with gr.Column(elem_id="threed_results"):
                with gr.Row():
                    generate_btn = gr.Button("Generate", variant="primary", elem_id="threed_generate")
                    open_folder_btn = ToolButton(folder_symbol, elem_id="threed_open_folder", tooltip="Open 3D output directory.")

                model_3d = gr.Model3D(label="3D Preview (.glb / .ply)", elem_id="threed_model3d", interactive=False, height=480)
                video_out = gr.Video(label="Orbit Video (.mp4)", elem_id="threed_video", interactive=False, visible=False)
                preview_img = gr.Image(label="Preview", elem_id="threed_preview_image", interactive=False, visible=False)
                download_files = gr.File(label="Download 3D Files", elem_id="threed_download_files", file_count="multiple", interactive=False)
                info_html = gr.HTML(elem_id="threed_info")
                html_log = gr.HTML(elem_id="threed_html_log", elem_classes="html-log")

        karras_choice = next((c for c in scheduler_choices if three_d_tools._map_comfy_scheduler(c) == "karras"), scheduler_choices[0])

        def _on_pipeline_change(pipe_val: str, sched_val: str | None = None):
            tool = _normalize_pipeline(pipe_val)
            choices = _model_choices(tool)
            sched_default = karras_choice if tool == "sv3d" else scheduler_choices[0]
            keep_user_sched = sched_val not in (None, scheduler_choices[0], karras_choice)
            return (
                gr.update(choices=choices, value=choices[0]),
                gr.update() if keep_user_sched else gr.update(value=sched_default),
                gr.update(visible=(tool == "hunyuan3d")),
                gr.update(visible=(tool == "trellis2")),
                gr.update(visible=(tool == "triposplat")),
                gr.update(visible=(tool == "sv3d")),
            )

        pipeline.change(
            fn=_on_pipeline_change,
            inputs=[pipeline, scheduler],
            outputs=[model_dropdown, scheduler, hy_group, tr_group, sp_group, sv_group],
            show_progress=False,
        )

        def _refresh_3d_models(pipe):
            model_dirs.invalidate_probe_cache()
            return gr.update(choices=_model_choices(pipe), value="Automatic")

        model_refresh_btn.click(
            fn=_refresh_3d_models,
            inputs=[pipeline],
            outputs=[model_dropdown],
            show_progress=False,
        )

        def _open_3d_folder():
            if getattr(getattr(shared, "cmd_opts", None), "hide_ui_dir_config", False):
                return
            try:
                target = mesh_export.resolve_3d_outdir(create=False)
            except OSError as exc:
                gr.Warning(str(exc))
                return
            util.open_folder(target)

        open_folder_btn.click(
            fn=_open_3d_folder,
            inputs=[],
            outputs=[],
            show_progress=False,
        )

        def _loading_status_3d(pipe_val, model_val):
            return gr.update(
                value=f"<div class='media-model-banner-text'>Loading {html.escape(str(pipe_val or '3D'))} pipeline ({html.escape(str(model_val or 'Automatic'))})...</div>",
                visible=True,
            )

        generate_btn.click(
            fn=_loading_status_3d,
            inputs=[pipeline, model_dropdown],
            outputs=[info_html],
            queue=False,
            show_progress=False,
        ).then(
            fn=call_queue.wrap_gradio_gpu_call(run_3d_webui, extra_outputs=[gr.update(), gr.update(), gr.update(), None, ""]),
            inputs=[
                pipeline,
                model_dropdown,
                input_image,
                mask_image,
                view_left,
                view_back,
                view_right,
                auto_rmbg,
                steps,
                cfg,
                seed,
                sampler_name,
                scheduler,
                octree_res,
                threshold,
                algorithm,
                trellis_res,
                generate_texture,
                num_gaussians,
                erode_radius,
                sv3d_width,
                sv3d_height,
                sv3d_frames,
                sv3d_elevation,
                sv3d_min_cfg,
                sv3d_fps,
            ],
            outputs=[model_3d, video_out, preview_img, download_files, info_html, html_log],
            show_progress="full",
        )

        parameters_copypaste.add_paste_fields("3d", input_image, None)

    return threed_interface
