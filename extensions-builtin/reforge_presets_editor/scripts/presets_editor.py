import json

import gradio as gr

from modules import (
    script_callbacks,
    sd_models,
    sd_samplers,
    sd_schedulers,
    shared,
    shared_items,
    ui_common,
    ui_components,
)
from modules_forge import user_presets

def _empty_field_values():
    return _dict_to_form({})[:-1]


def _num_str(val):
    return "" if val is None else str(val)


def _format_te_field(preset):
    if not preset:
        return ""
    if "sd_text_encoder" in preset:
        return preset["sd_text_encoder"]
    te_list = preset.get("text_encoders")
    if isinstance(te_list, list):
        return ", ".join(te_list)
    return str(te_list or "")


def _dict_to_form(preset):
    """Map a preset dict (or None) into editor widget values plus formatted JSON preview."""
    preset = preset or {}
    extra = user_presets.extra_editor_values(preset)

    hr_val = preset.get("enable_hr")
    if hr_val is True:
        hr_mode = "Enabled"
    elif hr_val is False:
        hr_mode = "Disabled"
    else:
        hr_mode = "Unchanged"

    ckpt = preset.get("checkpoint", "")
    sched_u = user_presets.schedule_widget_updates(ckpt, preset=preset, keep_values=False)
    neg_vis = user_presets._preset_accepts_negative(ckpt, preset.get("cfg_scale"))

    values = [
        ckpt,
        _format_te_field(preset),
        preset.get("sd_vae", ""),
        preset.get("sampler_name", ""),
        preset.get("scheduler", ""),
        _num_str(preset.get("steps")),
        _num_str(preset.get("cfg_scale")),
        _num_str(preset.get("width")),
        _num_str(preset.get("height")),
        _num_str(preset.get("batch_size")),
        _num_str(preset.get("img2img_denoising_strength", preset.get("denoising_strength"))),
        sched_u[0],
        hr_mode,
        preset.get("hr_upscaler", ""),
        _num_str(preset.get("hr_second_pass_steps")),
        _num_str(preset.get("hr_scale")),
        _num_str(preset.get("hr_resize_x")),
        _num_str(preset.get("hr_resize_y")),
        _num_str(preset.get("hr_cfg")),
        extra["hr_sampler_name"],
        extra["hr_scheduler"],
        preset.get("prompt_prefix", ""),
        gr.update(value=preset.get("negative_prompt_prefix", ""), visible=neg_vis),
        *sched_u[1:],
        *(extra[key] for key in user_presets.EXTRA_EDITOR_FIELDS),
        user_presets.target_tabs_to_ui_labels(preset),
    ]
    return [*values, json.dumps(preset, indent=2, ensure_ascii=False)]


def _form_to_dict(*values, existing=None):
    base_vals = values[:23]
    extra_vals = values[23:]
    (
        checkpoint,
        text_encoder,
        vae,
        sampler_name,
        scheduler,
        steps,
        cfg_scale,
        width,
        height,
        batch_size,
        denoising_strength,
        shift,
        hr_mode,
        hr_upscaler,
        hr_second_pass_steps,
        hr_scale,
        hr_resize_x,
        hr_resize_y,
        hr_cfg,
        hr_sampler_name,
        hr_scheduler,
        prompt_prefix,
        negative_prompt_prefix,
    ) = base_vals

    n_sigmas = len(user_presets.sigmas_recipe_field_specs())
    mu_res_mode = extra_vals[0] if len(extra_vals) >= 1 else "Unchanged"
    ztsnr_mode = extra_vals[1] if len(extra_vals) >= 2 else "Unchanged"
    sigma_raw_vals = extra_vals[2 : 2 + n_sigmas] if len(extra_vals) > 2 else ()
    extra, target_tabs_raw = user_presets.split_editor_tail(extra_vals[2 + n_sigmas:], inline=False)
    caps = user_presets.preset_sampling_capabilities(checkpoint, extra.get("model_type"))
    known = bool(caps.get("known"))
    parsed_shift = user_presets._inline_parse_float(shift, "Shift", minimum=0.0) if (not known or caps.get("supports_shift")) else None
    prev_neg_prefix = (existing or {}).get("negative_prompt_prefix")
    prev_recipes = (existing or {}).get("recipes") if isinstance((existing or {}).get("recipes"), dict) else {}

    payload = {
        "checkpoint": checkpoint,
        "sd_vae": vae,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "steps": user_presets._inline_parse_int(steps, "Steps", minimum=1),
        "cfg_scale": user_presets._inline_parse_float(cfg_scale, "CFG Scale", minimum=0.0),
        "width": user_presets._inline_parse_int(width, "Width", minimum=1),
        "height": user_presets._inline_parse_int(height, "Height", minimum=1),
        "batch_size": user_presets._inline_parse_int(batch_size, "Batch size", minimum=1),
        "img2img_denoising_strength": user_presets._parse_denoise(denoising_strength, "img2img denoising strength"),
        "shift": parsed_shift,
        "hr_upscaler": hr_upscaler,
        "hr_second_pass_steps": user_presets._inline_parse_int(hr_second_pass_steps, "Hires steps", minimum=0),
        "hr_scale": user_presets._inline_parse_float(hr_scale, "Upscale by", minimum=0.0),
        "hr_resize_x": user_presets._inline_parse_int(hr_resize_x, "Resize width to", minimum=0),
        "hr_resize_y": user_presets._inline_parse_int(hr_resize_y, "Resize height to", minimum=0),
        "hr_cfg": user_presets._inline_parse_float(hr_cfg, "Hires CFG Scale", minimum=0.0),
        "hr_sampler_name": hr_sampler_name,
        "hr_scheduler": hr_scheduler,
        "prompt_prefix": prompt_prefix,
    }

    user_presets.read_hires_fields(payload, extra, checkpoint)
    if user_presets._preset_accepts_negative(checkpoint, cfg_scale):
        payload["negative_prompt_prefix"] = negative_prompt_prefix
    elif isinstance(prev_neg_prefix, str) and prev_neg_prefix.strip():
        payload["negative_prompt_prefix"] = prev_neg_prefix

    if not known or caps.get("supports_mu_by_resolution"):
        mu_bool = user_presets._bool_from_tri_mode(mu_res_mode)
        if mu_bool is not None:
            payload["mu_by_resolution"] = mu_bool
    if not known or caps.get("supports_ztsnr"):
        z_bool = user_presets._bool_from_tri_mode(ztsnr_mode)
        if z_bool is not None:
            payload["ztsnr"] = z_bool
    rec_map = user_presets._parse_sigmas_recipe_form_fields(prev_recipes, checkpoint, sigma_raw_vals, caps=caps)
    if rec_map:
        payload["recipes"] = rec_map

    te_text = str(text_encoder or "").strip()
    if te_text:
        if "," in te_text:
            payload["text_encoders"] = [part.strip() for part in te_text.split(",") if part.strip()]
        else:
            payload["sd_text_encoder"] = te_text

    if hr_mode == "Enabled":
        payload["enable_hr"] = True
    elif hr_mode == "Disabled":
        payload["enable_hr"] = False

    if target_tabs_raw is not None:
        norm_tabs = user_presets.ui_labels_to_target_tabs(target_tabs_raw)
        if norm_tabs is not None:
            payload["target_tabs"] = norm_tabs
    elif existing and "target_tabs" in existing:
        payload["target_tabs"] = existing["target_tabs"]

    normalized = user_presets.normalize_preset(payload)
    user_presets.prune_incompatible_schedule_fields(normalized, checkpoint)
    return normalized


def _model_choices():
    ckpts = [""] + sd_models.checkpoint_tiles(use_short=shared.opts.sd_checkpoint_dropdown_use_short)
    tes = [""] + shared_items.sd_text_encoder_items()
    vaes = [""] + shared_items.sd_vae_items()
    return ckpts, shared_items.module_choices(tes), shared_items.module_choices(vaes)


def _load_editor_form(preset):
    """Refresh model choices while preserving custom and previously saved values."""
    values = _dict_to_form(preset)
    for index, choices in enumerate(_model_choices()):
        value = values[index]
        if value and not any(value == (c[1] if isinstance(c, tuple) else c) for c in choices):
            choices.append((value, value) if choices and isinstance(choices[0], tuple) else value)
        values[index] = gr.update(choices=choices, value=value)
    return values


class PresetsEditorUI:
    """Gradio UI wrapper for managing user-defined presets in presets.json."""

    def __init__(self):
        self.select = None
        self.refresh_btn = None
        self.apply_btn = None
        self.name_box = None
        self.save_btn = None
        self.new_btn = None
        self.dup_btn = None
        self.ren_btn = None
        self.del_btn = None
        self.capture_t2i_btn = None
        self.capture_i2i_btn = None
        self.capture_vid_btn = None
        self.capture_aud_btn = None
        self.capture_models_btn = None
        self.clear_btn = None
        self.status = None
        self.json_preview = None
        self.form_fields = []
        self.checkpoint_comp = None
        self.te_comp = None
        self.vae_comp = None
        self.target_tabs_comp = None

    def build(self):
        ckpts, tes, vaes = _model_choices()
        sampler_choices = [""] + [x.name for x in sd_samplers.visible_samplers()]
        scheduler_choices = [""] + sd_schedulers.visible_scheduler_labels()
        upscaler_choices = ["", *shared.latent_upscale_modes, *[x.name for x in shared.sd_upscalers]]
        preset_choices = user_presets.list_preset_choices()

        with gr.Blocks(analytics_enabled=False) as interface:
            with gr.Group(elem_id="reforge_presets_editor"):
                gr.Markdown(
                    "Create and manage custom presets stored in `presets.json` inside your data directory. "
                    "Select a preset here to edit it. Click **Apply to UI** to activate it. "
                    "Leave any field blank (`Unchanged`) to avoid overriding it when applying a preset."
                )

                with gr.Row(elem_id="reforge_presets_editor_header", equal_height=False):
                    self.select = gr.Dropdown(
                        label="Preset",
                        choices=preset_choices,
                        value=user_presets.NONE_CHOICE,
                        allow_custom_value=True,
                        elem_id="presets_editor_select",
                        scale=3,
                    )
                    self.refresh_btn = ui_components.ToolButton(
                        value=ui_common.refresh_symbol,
                        elem_id="presets_editor_refresh",
                        tooltip="Reload presets and model lists",
                    )
                    self.apply_btn = gr.Button("Apply to UI", variant="primary", elem_id="presets_editor_apply", scale=1)

                with gr.Row(elem_id="reforge_presets_editor_actions", equal_height=False):
                    self.name_box = gr.Textbox(
                        label="Preset Name",
                        placeholder="e.g. Anima, Illustrious, SDXL (blank uses selected)",
                        max_lines=1,
                        elem_id="presets_editor_name",
                        scale=3,
                    )
                    self.save_btn = gr.Button("Save", variant="primary", elem_id="presets_editor_save", scale=1)
                    self.new_btn = gr.Button("New", elem_id="presets_editor_new", scale=1)
                    self.dup_btn = gr.Button("Duplicate", elem_id="presets_editor_duplicate", scale=1)
                    self.ren_btn = gr.Button("Rename", elem_id="presets_editor_rename", scale=1)
                    self.del_btn = gr.Button("Delete", variant="stop", elem_id="presets_editor_delete", scale=1)

                with gr.Row(elem_id="reforge_presets_editor_capture", equal_height=False):
                    self.capture_t2i_btn = gr.Button("Capture from txt2img", elem_id="presets_editor_capture_t2i")
                    self.capture_i2i_btn = gr.Button("Capture from img2img", elem_id="presets_editor_capture_i2i")
                    self.capture_vid_btn = gr.Button("Capture from Video", elem_id="presets_editor_capture_video")
                    self.capture_aud_btn = gr.Button("Capture from Audio", elem_id="presets_editor_capture_audio")
                    self.capture_models_btn = gr.Button("Capture current models", elem_id="presets_editor_capture_models")
                    self.clear_btn = gr.Button("Clear fields", elem_id="presets_editor_clear")

                self.status = gr.HTML("", elem_id="presets_editor_status")

                with gr.Row(elem_id="reforge_presets_editor_tabs_row", equal_height=False):
                    self.target_tabs_comp = gr.CheckboxGroup(
                        label="Apply to tabs",
                        choices=user_presets.PRESET_TAB_UI_CHOICES,
                        value=list(user_presets.PRESET_TAB_UI_CHOICES),
                        elem_id="presets_editor_target_tabs",
                        elem_classes=["compact-checkbox-group"],
                    )

                with gr.Accordion("Model options", open=True):
                    with gr.Row():
                        model_type = gr.Dropdown(label="Model type (optional)", choices=user_presets.model_type_choices(),
                                                 value="Auto", elem_id="presets_editor_model_type")
                        self.checkpoint_comp = gr.Dropdown(
                            label="Checkpoint",
                            choices=ckpts,
                            value="",
                            allow_custom_value=True,
                            elem_id="presets_editor_checkpoint",
                        )
                        self.te_comp = gr.Dropdown(
                            label="Text Encoder (or comma-separated list)",
                            choices=tes,
                            value="",
                            allow_custom_value=True,
                            elem_id="presets_editor_te",
                        )
                        self.vae_comp = gr.Dropdown(
                            label="VAE",
                            choices=vaes,
                            value="",
                            allow_custom_value=True,
                            elem_id="presets_editor_vae",
                        )

                with gr.Accordion("Sampling & dimensions", open=True):
                    with gr.Row():
                        sampler_name = gr.Dropdown(label="Sampler", choices=sampler_choices, value="", allow_custom_value=True, elem_id="presets_editor_sampler")
                        scheduler = gr.Dropdown(label="Scheduler", choices=scheduler_choices, value="", allow_custom_value=True, elem_id="presets_editor_scheduler")
                        steps = gr.Textbox(label="Steps", placeholder="Unchanged", max_lines=1, elem_id="presets_editor_steps")
                        cfg_scale = gr.Textbox(label="CFG Scale", placeholder="Unchanged", max_lines=1, elem_id="presets_editor_cfg")
                    with gr.Row():
                        width = gr.Textbox(label="Width", placeholder="Unchanged", max_lines=1, elem_id="presets_editor_width")
                        height = gr.Textbox(label="Height", placeholder="Unchanged", max_lines=1, elem_id="presets_editor_height")
                        batch_size = gr.Textbox(label="Batch size", placeholder="Unchanged", max_lines=1, elem_id="presets_editor_batch_size")
                        denoising_strength = gr.Textbox(label="img2img denoise", placeholder="Unchanged", max_lines=1, elem_id="presets_editor_denoising")
                        shift = gr.Textbox(label="Shift", placeholder="Unchanged", max_lines=1, elem_id="presets_editor_shift")
                    with gr.Row():
                        mu_by_resolution = gr.Dropdown(label="Mu by resolution", choices=["Unchanged", "Enabled", "Disabled"], value="Unchanged", visible=False, allow_custom_value=False, elem_id="presets_editor_mu_by_resolution")
                        ztsnr = gr.Dropdown(label="Zero Terminal SNR", choices=["Unchanged", "Enabled", "Disabled"], value="Unchanged", visible=False, allow_custom_value=False, elem_id="presets_editor_ztsnr")
                        sigma_comps = [
                            gr.Textbox(label=field.label, placeholder="Unchanged", max_lines=1, visible=False, elem_id=f"presets_editor_recipe_{r_name}_{field.name}")
                            for r_name, field in user_presets.sigmas_recipe_field_specs()
                        ]

                with gr.Accordion("Hires. fix", open=False):
                    hires = user_presets.create_hires_fields(inline=False, upscalers=upscaler_choices)
                    extra_fields = {"model_type": model_type, **hires}

                with gr.Accordion("Prompt prefixes", open=False):
                    with gr.Row():
                        prompt_prefix = gr.Textbox(label="Prompt prefix", placeholder="Optional text prepended to prompt on apply", lines=2, elem_id="presets_editor_prompt_prefix")
                        negative_prompt_prefix = gr.Textbox(label="Negative prompt prefix", placeholder="Optional text prepended to negative prompt on apply", lines=2, elem_id="presets_editor_neg_prompt_prefix")

                with gr.Accordion("Preset JSON", open=False):
                    self.json_preview = gr.Textbox(label="Stored preset JSON", lines=8, interactive=False, elem_id="presets_editor_json")

            self.form_fields = [
                self.checkpoint_comp,
                self.te_comp,
                self.vae_comp,
                sampler_name,
                scheduler,
                steps,
                cfg_scale,
                width,
                height,
                batch_size,
                denoising_strength,
                shift,
                hires["enable_hr"],
                hires["hr_upscaler"],
                hires["hr_second_pass_steps"],
                hires["hr_scale"],
                hires["hr_resize_x"],
                hires["hr_resize_y"],
                hires["hr_cfg"],
                hires["hr_sampler_name"],
                hires["hr_scheduler"],
                prompt_prefix,
                negative_prompt_prefix,
                mu_by_resolution,
                ztsnr,
                *sigma_comps,
                *(extra_fields[key] for key in user_presets.EXTRA_EDITOR_FIELDS),
                self.target_tabs_comp,
            ]

            for comp in (
                self.select,
                self.refresh_btn,
                self.apply_btn,
                self.name_box,
                self.save_btn,
                self.new_btn,
                self.dup_btn,
                self.ren_btn,
                self.del_btn,
                self.capture_t2i_btn,
                self.capture_i2i_btn,
                self.capture_vid_btn,
                self.capture_aud_btn,
                self.capture_models_btn,
                self.clear_btn,
                self.json_preview,
                *self.form_fields,
            ):
                comp.do_not_save_to_config = True

            self.baseline = gr.State(None)

            def _on_select(name):
                try:
                    preset = user_presets.get_preset(name)
                except (RuntimeError, OSError) as exc:
                    raise gr.Error(str(exc)) from exc
                return user_presets.draft_fields(name, preset, _load_editor_form(preset))

            self.select.change(
                fn=_on_select,
                inputs=[self.select],
                outputs=self.form_outputs(),
                show_progress=False,
            )

            self.clear_btn.click(
                fn=lambda: [*_dict_to_form(None), user_presets._format_status("Editor fields cleared")],
                inputs=[],
                outputs=[*self.form_fields, self.json_preview, self.status],
                show_progress=False,
            )

            base_controls = [shift, mu_by_resolution, ztsnr, *sigma_comps]
            user_presets.bind_schedule_fields(self.checkpoint_comp, cfg_scale, negative_prompt_prefix, base_controls, extra_fields)
            cfg_scale.change(
                fn=lambda ckpt_val, cfg_val: gr.update(visible=user_presets._preset_accepts_negative(ckpt_val, cfg_val)),
                inputs=[self.checkpoint_comp, cfg_scale],
                outputs=[negative_prompt_prefix],
                show_progress=False,
            )

            def _capture_active_models(cfg_val, hr_checkpoint):
                ckpt_cur = getattr(shared.opts, "sd_model_checkpoint", "") or ""
                neg_u = gr.update(visible=user_presets._preset_accepts_negative(ckpt_cur, cfg_val))
                sched_u = user_presets.schedule_widget_updates(ckpt_cur, keep_values=True)
                hr_u = user_presets._hr_cap_updates(ckpt_cur, "Auto", hr_checkpoint, keep_values=True)
                hr_u["model_type"]["value"] = "Auto"
                return [
                    ckpt_cur,
                    getattr(shared.opts, "sd_text_encoder", "") or "",
                    getattr(shared.opts, "sd_vae", "") or "",
                    neg_u,
                    *sched_u,
                    *(hr_u[key] for key in user_presets.HR_DYNAMIC_KEYS),
                    user_presets._format_status("Captured current model options"),
                ]

            self.capture_models_btn.click(
                fn=_capture_active_models,
                inputs=[cfg_scale, hires["hr_checkpoint_name"]],
                outputs=[self.checkpoint_comp, self.te_comp, self.vae_comp, negative_prompt_prefix,
                         *base_controls, *(extra_fields[key] for key in user_presets.HR_DYNAMIC_KEYS), self.status],
                show_progress=False,
            )

        return interface

    def form_outputs(self):
        return [*self.form_fields, self.json_preview, self.baseline]

    def receive_save(self, saved, selected, baseline, target_name, *fields):
        if (target_name or "").strip():
            return gr.skip()
        return user_presets.sync_draft(saved, selected, baseline, fields, lambda preset, _: _load_editor_form(preset))

    def form_updates_for(self, preset):
        return _dict_to_form(preset)

    def form_noop_updates(self):
        return [gr.update() for _ in self.form_outputs()]

    def bind_demo_events(self, demo, tabs, sync_dropdowns, refresh_dropdown_updates, status_targets):
        """Wire cross-tab actions once demo Blocks are assembled."""

        def _refresh_all(selected_name):
            try:
                preset = user_presets.get_preset(selected_name)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            return [
                *refresh_dropdown_updates(selected=selected_name),
                *user_presets.draft_fields(selected_name, preset, _load_editor_form(preset)),
                *[user_presets._format_status("Presets and model lists refreshed") for _ in status_targets],
            ]

        self.refresh_btn.click(
            fn=_refresh_all,
            inputs=[self.select],
            outputs=[*sync_dropdowns, *self.form_outputs(), *status_targets],
            show_progress=False,
        )

        def _save(selected, baseline, target_name, *field_vals):
            name = (target_name or "").strip() or (selected or "").strip()
            if not name or name == user_presets.NONE_CHOICE:
                raise gr.Error("Enter a preset name first.")
            same = name == (selected or "").strip()
            existing = baseline[1] if same and baseline and baseline[0] == name else None
            data = _form_to_dict(*field_vals, existing=existing)
            try:
                saved = user_presets.upsert_preset(name, data, expected=existing if same else user_presets._UNCHECKED)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            msg = user_presets._format_status(f"Saved preset '{name}'")
            return [*refresh_dropdown_updates(selected=name), "", *user_presets.draft_fields(name, saved, _dict_to_form(saved)), *[msg for _ in status_targets]]

        saved_event = self.save_btn.click(
            fn=_save,
            inputs=[self.select, self.baseline, self.name_box, *self.form_fields],
            outputs=[*sync_dropdowns, self.name_box, *self.form_outputs(), *status_targets],
            show_progress=False,
        )

        def _new(target_name, *field_vals):
            name = (target_name or "").strip()
            if not name or name == user_presets.NONE_CHOICE:
                raise gr.Error("Enter a name for the new preset.")
            try:
                existing = user_presets.get_preset(name)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            if existing is not None:
                raise gr.Error(f"Preset {name!r} already exists.")
            data = _form_to_dict(*field_vals)
            try:
                saved = user_presets.upsert_preset(name, data)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            msg = user_presets._format_status(f"Created preset '{name}'")
            return [*refresh_dropdown_updates(selected=name), "", *user_presets.draft_fields(name, saved, _dict_to_form(saved)), *[msg for _ in status_targets]]

        self.new_btn.click(
            fn=_new,
            inputs=[self.name_box, *self.form_fields],
            outputs=[*sync_dropdowns, self.name_box, *self.form_outputs(), *status_targets],
            show_progress=False,
        )

        def _duplicate(selected, target_name):
            src = (selected or "").strip()
            dst = (target_name or "").strip()
            if not src or src == user_presets.NONE_CHOICE:
                raise gr.Error("Select an existing preset to duplicate.")
            if not dst or dst == user_presets.NONE_CHOICE:
                raise gr.Error("Enter a new name in Preset Name to duplicate into.")
            try:
                existing = user_presets.get_preset(src)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            if existing is None:
                raise gr.Error(f"Preset {src!r} does not exist.")
            try:
                dst_existing = user_presets.get_preset(dst)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            if dst_existing is not None:
                raise gr.Error(f"Preset {dst!r} already exists.")
            try:
                saved = user_presets.upsert_preset(dst, existing)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            msg = user_presets._format_status(f"Duplicated '{src}' to '{dst}'")
            return [*refresh_dropdown_updates(selected=dst), "", *user_presets.draft_fields(dst, saved, _dict_to_form(saved)), *[msg for _ in status_targets]]

        self.dup_btn.click(
            fn=_duplicate,
            inputs=[self.select, self.name_box],
            outputs=[*sync_dropdowns, self.name_box, *self.form_outputs(), *status_targets],
            show_progress=False,
        )

        def _rename(selected, target_name):
            src = (selected or "").strip()
            dst = (target_name or "").strip()
            if not src or src == user_presets.NONE_CHOICE:
                raise gr.Error("Select an existing preset to rename.")
            if not dst or dst == user_presets.NONE_CHOICE:
                raise gr.Error("Enter a new name in Preset Name.")
            try:
                renamed = user_presets.rename_preset(src, dst)
            except (KeyError, ValueError, RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            msg = user_presets._format_status(f"Renamed '{src}' to '{dst}'")
            return [*refresh_dropdown_updates(selected=dst), "", *user_presets.draft_fields(dst, renamed, _dict_to_form(renamed)), *[msg for _ in status_targets]]

        self.ren_btn.click(
            fn=_rename,
            inputs=[self.select, self.name_box],
            outputs=[*sync_dropdowns, self.name_box, *self.form_outputs(), *status_targets],
            show_progress=False,
        )

        def _delete(selected):
            name = (selected or "").strip()
            if not name or name == user_presets.NONE_CHOICE:
                raise gr.Error("Select a preset to delete.")
            try:
                deleted = user_presets.delete_preset(name)
            except (RuntimeError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
            if not deleted:
                raise gr.Error(f"Preset {name!r} does not exist.")
            msg = user_presets._format_status(f"Deleted preset '{name}'")
            return [*refresh_dropdown_updates(selected=user_presets.NONE_CHOICE), *_dict_to_form(None), None, *[msg for _ in status_targets]]

        self.del_btn.click(
            fn=_delete,
            inputs=[self.select],
            outputs=[*sync_dropdowns, *self.form_outputs(), *status_targets],
            show_progress=False,
        )

        for tabname, btn in (
            ("txt2img", self.capture_t2i_btn),
            ("img2img", self.capture_i2i_btn),
            ("video", self.capture_vid_btn),
            ("audio", self.capture_aud_btn),
        ):
            tab_map = tabs.get(tabname) or {}
            capture_items = [(field, comp) for field, comp in tab_map.items() if field not in user_presets.CAPTURE_EXCLUDED]
            if capture_items:
                def _capture(current_tabs_val, *vals, _tab=tabname, _items=capture_items):
                    raw = {field: val for (field, _), val in zip(_items, vals, strict=True)}
                    captured = user_presets.capture_from_ui(
                        raw,
                        include_models=True,
                        include_hires=(_tab == "txt2img"),
                        include_shift=True,
                    )
                    norm_tabs = user_presets.ui_labels_to_target_tabs(current_tabs_val)
                    if norm_tabs is not None:
                        captured["target_tabs"] = norm_tabs
                    msg = user_presets._format_status(
                        f"Captured settings from {user_presets.PRESET_TAB_LABELS.get(_tab, _tab)} (click Save/New to store)"
                    )
                    return [*_dict_to_form(captured), *[msg for _ in status_targets]]

                btn.click(
                    fn=_capture,
                    inputs=[self.target_tabs_comp, *[comp for _, comp in capture_items]],
                    outputs=[*self.form_fields, self.json_preview, *status_targets],
                    show_progress=False,
                )
            else:
                btn.click(
                    fn=lambda _tab=tabname: user_presets._gradio_return(
                        status_targets,
                        [user_presets._format_status(f"{_tab} tab is hidden", is_error=True) for _ in status_targets],
                    ),
                    inputs=[],
                    outputs=status_targets,
                    show_progress=False,
                )

        return saved_event


def on_ui_tabs():
    editor_ui = PresetsEditorUI()
    interface = editor_ui.build()
    user_presets.register_editor(editor_ui)
    return [(interface, "Presets", "presets")]


script_callbacks.on_ui_tabs(on_ui_tabs)
