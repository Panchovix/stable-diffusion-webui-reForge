from collections import OrderedDict
from contextlib import nullcontext
import html
import json
from typing import Optional
import gradio as gr

from modules import errors, ui_common, shared, script_callbacks, scripts, sd_models, sysinfo, timer, shared_items
from modules.options import options_section
from modules.shared import opts
from modules.ui_components import FormRow
from modules.ui_gradio_extensions import reload_javascript
from concurrent.futures import ThreadPoolExecutor, as_completed


def to_ui_value(key, value):
    if key == "sd_text_encoder":
        from modules import sd_text_encoder
        return sd_text_encoder.to_ui_value(value)
    if key == "sd_model_checkpoint" and value:
        info = sd_models.get_closet_checkpoint_match(value)
        if info is not None:
            use_short = getattr(opts, "sd_checkpoint_dropdown_use_short", False)
            return getattr(info, "short_title", info.title) if use_short else info.title
    return value


def from_ui_value(key, value):
    if key == "refiner_lora_replacement":
        from modules_forge.refiner_loras import parse_rules
        try:
            parse_rules(value)
        except ValueError as exc:
            raise gr.Error(f"Invalid Refiner LoRA rules. {exc}") from exc
    if key == "sd_text_encoder":
        from modules import sd_text_encoder
        previous = opts.data.get(key, opts.data_labels[key].default)
        return sd_text_encoder.from_ui_value(value, previous=previous)
    if key in ("sdnq_group_size", "sdnq_hadamard_group_size") and isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    return value


def _clone_snapshot_data(obj):
    if isinstance(obj, list):
        return [_clone_snapshot_data(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_snapshot_data(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _clone_snapshot_data(v) for k, v in obj.items()}
    if isinstance(obj, set):
        return {_clone_snapshot_data(x) for x in obj}
    return obj


def _setting_ui_value(key):
    info = opts.data_labels[key]
    html_fn = getattr(info, "_html_fn", None)
    return str(html_fn()).strip() if html_fn is not None else to_ui_value(key, getattr(opts, key))


def _setting_snapshot(key):
    info = opts.data_labels[key]
    value = _setting_ui_value(key)
    raw_args = info.component_args() if callable(info.component_args) else info.component_args
    if key == "video_profile":
        from modules_forge import media

        raw_args = {**raw_args, "visible": True if media.video_codec() == "h264" else "hidden",
                    "interactive": media.video_crf() > 0}
    clean_args = {k: v for k, v in (raw_args or {}).items() if k not in {'precision'}}
    return value, raw_args, clean_args, (_clone_snapshot_data(value), _clone_snapshot_data(clean_args))


def get_value_for_setting(key):
    value, _raw_args, clean_args, _snap = _setting_snapshot(key)

    return gr.update(value=value, **clean_args)


_LAZY_SETTINGS_CHOICES_THRESHOLD = 80


def create_setting_component(key, is_quicksettings=False):
    info = opts.data_labels[key]
    val, args, _clean_args, snapshot = _setting_snapshot(key)
    t = type(info.default)

    if info.component is not None:
        comp = info.component
    elif t == str:
        comp = gr.Textbox
    elif t == int:
        comp = gr.Number
    elif t == bool:
        comp = gr.Checkbox
    else:
        raise Exception(f'bad options item type: {t} for key {key}')

    elem_id = f"setting_{key}"

    if comp == gr.State:
        res = gr.State(val)
        res._initial_setting_snapshot = snapshot
        return res

    build_args = args
    deferred_full_choices = False
    if (
        not is_quicksettings
        and "Settings" not in getattr(opts, "hidden_tabs", [])
        and isinstance(comp, type)
        and issubclass(comp, gr.Dropdown)
        and isinstance(args, dict)
        and isinstance(args.get("choices"), (list, tuple))
        and len(args["choices"]) > _LAZY_SETTINGS_CHOICES_THRESHOLD
    ):
        full_choices = list(args["choices"])
        selected_set = set(val) if isinstance(val, (list, tuple, set)) else ({val} if val is not None else set())
        initial_choices = [c for c in full_choices if (c[1] if isinstance(c, (tuple, list)) else c) in selected_set]
        build_args = {**args, "choices": initial_choices}
        deferred_clean = {**_clean_args, "choices": initial_choices}
        snapshot = (_clone_snapshot_data(val), _clone_snapshot_data(deferred_clean))
        deferred_full_choices = True

    if info.refresh is not None:
        # Keep each refresh button on the same line as its setting.
        row_args = dict(elem_classes="quicksetting-with-refresh", variant="compact", equal_height=False) if is_quicksettings else {}
        with FormRow(**row_args):
            res = comp(label=info.label, value=val, elem_id=elem_id, **(build_args or {}))
            ui_common.create_refresh_button(res, info.refresh, info.component_args, f"refresh_{key}")
    else:
        res = comp(label=info.label, value=val, elem_id=elem_id, **(build_args or {}))

    res._initial_setting_snapshot = snapshot
    if deferred_full_choices:
        res._deferred_full_choices = True
    return res


_SDNQ_WEIGHT_RELOAD_KEYS = (
    "sdnq_weights_dtype",
    "sdnq_quantized_matmul",
    "sdnq_weights_dtype_te",
    "sdnq_use_svd",
    "sdnq_svd_rank",
    "sdnq_svd_steps",
    "sdnq_quantize_on_gpu",
    "sdnq_group_size",
    "sdnq_use_hadamard",
    "sdnq_hadamard_group_size",
    "sdnq_use_codebook",
    "sdnq_use_dynamic_quantization",
    "sdnq_dynamic_loss_threshold",
    "sdnq_dequantize_fp32",
    "sdnq_lora_mode",
    "sdnq_modules_to_not_convert",
    "sdnq_quantize_conv_layers",
    "sdnq_quantize_embedding_layers",
)
_SDNQ_ATTN_RELOAD_KEYS = (
    "sdnq_attn_dtype",
    "sdnq_attn_smooth_k",
    "sdnq_attn_hadamard",
)
_COALESCED_RELOAD_KEYS = (
    "sd_model_checkpoint",
    "sd_text_encoder",
    "sd_text_encoder_dtype",
    "sd_unet_dtype",
    "attention_kernel",
    "torch_compile",
    *_SDNQ_WEIGHT_RELOAD_KEYS,
    *_SDNQ_ATTN_RELOAD_KEYS,
)
_FULL_MODEL_RELOAD_KEYS = (
    "sd_unet_dtype",
    "sd_text_encoder_dtype",
    "attention_kernel",
    *_SDNQ_WEIGHT_RELOAD_KEYS,
    *_SDNQ_ATTN_RELOAD_KEYS,
)


class UiSettings:
    submit = None
    result = None
    interface = None
    components = None
    component_dict = None
    component_snapshots = None
    dummy_component = None
    quicksettings_list = None
    quicksettings_names = None
    text_settings = None
    model_revision = None
    _last_model_state = None
    _model_rev = 0
    show_all_pages = None
    show_one_page = None
    search_input = None
    settings_tab = None
    tab_layout = None

    def _current_model_state(self):
        m = sd_models.model_data.sd_model
        info = getattr(m, "sd_checkpoint_info", None)
        return (
            id(m) if m is not None else None,
            getattr(info, "filename", None),
            getattr(m, "attention_kernel", None),
            opts.data.get("attention_kernel"),
            opts.data.get("sd_model_checkpoint"),
            opts.data.get("sd_checkpoint_load_mode"),
            opts.data.get("sd_vae"),
            opts.data.get("sd_text_encoder"),
            opts.data.get("sd_text_encoder_show_checkpoints", False),
            opts.data.get("family_accordion_state", "Open"),
            getattr(m, "_te_fallback_notice", None),
            getattr(getattr(m, "forge_objects", None), "_vae_fallback_notice", None),
            opts.data.get("dit_checkpoints", opts.get_default("dit_checkpoints")),
            tuple(opts.data.get(k, "") for k in ("extra_ckpt_dirs", "extra_diffusion_models_dirs", "extra_text_encoders_dirs", "extra_vae_dirs")),
        )

    def next_model_revision(self):
        state = self._current_model_state()
        if state == self._last_model_state:
            return gr.skip()
        self._last_model_state = state
        self._model_rev += 1
        return str(self._model_rev)

    def run_settings(self, *args):
        pending = []

        for key, value, comp in zip(opts.data_labels.keys(), args, self.components):
            value = from_ui_value(key, value)
            assert comp == self.dummy_component or opts.same_type(value, opts.data_labels[key].default), f"Bad value for setting {key}: {value}; expecting {type(opts.data_labels[key].default).__name__}"
            if comp == self.dummy_component:
                continue
            option = opts.data_labels[key]
            if not option.do_not_save and opts.data.get(key, option.default) != value:
                pending.append((key, value))

        from modules.call_queue import manual_model_selection
        with manual_model_selection(k for k, _ in pending):
            return self._apply_settings(pending)

    def _apply_settings(self, pending):
        from modules_forge import flow_match

        updates = dict(pending)
        curves = flow_match.CURVES.values()
        if any(key in updates for key in curves):
            try:
                flow_match.validate({key: updates.get(key, getattr(opts, key)) for key in curves})
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
        changed = []
        reload_pending = [(k, v) for k, v in pending if k in _COALESCED_RELOAD_KEYS]
        if len(reload_pending) <= 1:
            for key, value in pending:
                if opts.set(key, value):
                    changed.append(key)
        else:
            rollback = []
            reload_set = set(_COALESCED_RELOAD_KEYS)
            for key, value in reload_pending:
                existed = key in opts.data
                oldval = opts.data.get(key, opts.data_labels[key].default)
                if opts.set(key, value, run_callbacks=False):
                    rollback.append((key, existed, oldval))
                    changed.append(key)

            for key, value in pending:
                if key not in reload_set and opts.set(key, value):
                    changed.append(key)

            changed_reload = {k for k, _, _ in rollback}
            def _is_active_full_reload_key(k):
                if k in _SDNQ_WEIGHT_RELOAD_KEYS:
                    return (
                        getattr(opts, "sd_unet_dtype", "Automatic") == "sdnq"
                        or getattr(opts, "sd_text_encoder_dtype", "Automatic") == "sdnq"
                    )
                if k in _SDNQ_ATTN_RELOAD_KEYS:
                    return getattr(opts, "attention_kernel", "Automatic") == "sdnq"
                return True

            callback_keys = []
            if "sd_model_checkpoint" in changed_reload:
                callback_keys = ["sd_model_checkpoint"]
            else:
                full_match = next(
                    (k for k in _FULL_MODEL_RELOAD_KEYS if k in changed_reload and _is_active_full_reload_key(k)),
                    None,
                )
                if full_match is not None:
                    callback_keys = [full_match]
                else:
                    callback_keys = [k for k in ("sd_text_encoder", "torch_compile") if k in changed_reload]

            for cb_key in callback_keys:
                cb = opts.data_labels[cb_key].onchange
                if cb is None:
                    continue
                try:
                    cb()
                except Exception as e:
                    errors.display(e, f"changing setting {cb_key}")
                    for r_key, r_existed, r_old in reversed(rollback):
                        if r_existed:
                            opts.data[r_key] = r_old
                        else:
                            opts.data.pop(r_key, None)
                        if r_key in changed:
                            changed.remove(r_key)
                    break

        try:
            opts.save(shared.config_filename)
        except (RuntimeError, AssertionError, OSError) as e:
            if isinstance(e, OSError):
                errors.display(e, "saving settings")
            return opts.dumpjson(include_comments=False), f'{len(changed)} settings changed without save: {", ".join(changed)}.'
        return opts.dumpjson(include_comments=False), f'{len(changed)} settings changed{": " if changed else ""}{", ".join(changed)}.'

    def run_settings_single(self, value, key):
        from modules.call_queue import manual_model_selection
        with manual_model_selection((key,)):
            return self._apply_setting_single(value, key)

    def _apply_setting_single(self, value, key):
        raw_value = value
        value = from_ui_value(key, value)

        def _reject_or_skip():
            if raw_value != to_ui_value(key, getattr(opts, key)):
                return get_value_for_setting(key), gr.skip()
            return gr.skip(), gr.skip()

        if not opts.same_type(value, opts.data_labels[key].default):
            return _reject_or_skip()

        if value is None:
            return _reject_or_skip()

        try:
            changed = opts.set(key, value)
        except (AssertionError, RuntimeError) as e:
            errors.display(e, f"changing setting {key}")
            return _reject_or_skip()

        if not changed:
            return _reject_or_skip()

        try:
            opts.save(shared.config_filename)
        except OSError as e:
            errors.display(e, "saving settings")
            gr.Warning(f"Setting '{key}' changed in memory, but saving config.json failed: {e}")
        except (RuntimeError, AssertionError):
            pass

        new_ui_value = to_ui_value(key, getattr(opts, key))
        if isinstance(raw_value, list) and new_ui_value == raw_value:
            return gr.skip(), opts.dumpjson(include_comments=False)

        return get_value_for_setting(key), opts.dumpjson(include_comments=False)

    def register_settings(self):
        script_callbacks.ui_settings_callback()

    def create_ui(self, loadsave, dummy_component):
        self.components = []
        self.component_dict = {}
        self.component_snapshots = {}
        self.dummy_component = dummy_component

        shared.settings_components = self.component_dict

        # we add this as late as possible so that scripts have already registered their callbacks
        opts.data_labels.update(options_section(('callbacks', "Callbacks", "system"), {
            **shared_items.callbacks_order_settings(),
        }))

        opts.reorder()

        with gr.Blocks(analytics_enabled=False) as settings_interface:
            with gr.Row():
                with gr.Column(scale=6):
                    self.submit = gr.Button(value="Apply settings", variant='primary', elem_id="settings_submit")
                with gr.Column():
                    restart_gradio = gr.Button(value='Reload UI', variant='primary', elem_id="settings_restart_gradio")

            self.result = gr.HTML(elem_id="settings_result")

            self.quicksettings_names = opts.quicksettings_list
            self.quicksettings_names = {x: i for i, x in enumerate(self.quicksettings_names) if x not in ('quicksettings', 'reForge_preset')}

            self.quicksettings_list = []

            previous_section = None
            current_tab = None
            current_row = None
            used_section_ids = set()
            with gr.Tabs(elem_id="settings"):
                for i, (k, item) in enumerate(opts.data_labels.items()):
                    section_must_be_skipped = item.section[0] is None

                    if previous_section != item.section and not section_must_be_skipped:
                        elem_id, text = item.section

                        previous_section = item.section

                        if current_tab is not None:
                            current_row.__exit__()
                            current_tab.__exit__()

                        section_elem_id = elem_id
                        if section_elem_id in used_section_ids:
                            suffix = 2
                            while f"{elem_id}_{suffix}" in used_section_ids:
                                suffix += 1
                            section_elem_id = f"{elem_id}_{suffix}"
                        used_section_ids.add(section_elem_id)

                        current_tab = gr.TabItem(elem_id=f"settings_{section_elem_id}", label=text)
                        current_tab.__enter__()
                        current_row = gr.Column(elem_id=f"column_settings_{section_elem_id}", variant='compact')
                        current_row.__enter__()

                        previous_section = item.section

                    if section_must_be_skipped:
                        self.components.append(dummy_component)
                    elif k == "reForge_preset":
                        # Applying Settings must never activate the preset being edited.
                        gr.HTML('<div id="reforge_preset_settings_mount"></div>')
                        self.components.append(dummy_component)
                    elif k in self.quicksettings_names and not shared.cmd_opts.freeze_settings:
                        self.quicksettings_list.append((i, k, item))
                        self.components.append(dummy_component)
                    else:
                        if k == "ui_tab_order" and "hidden_tabs" not in self.quicksettings_names:
                            self.tab_layout = gr.HTML(elem_id="reforge_tab_layout")
                        component = create_setting_component(k)
                        self.component_dict[k] = component
                        self.component_snapshots[k] = getattr(component, "_initial_setting_snapshot", None)
                        self.components.append(component)

                if current_tab is not None:
                    current_row.__exit__()
                    current_tab.__exit__()

                with gr.TabItem("Defaults", id="defaults", elem_id="settings_tab_defaults"):
                    loadsave.create_ui()

                with gr.TabItem("Sysinfo", id="sysinfo", elem_id="settings_tab_sysinfo"):
                    gr.HTML('<a href="./internal/sysinfo-download" class="sysinfo_big_link" download>Download system info</a><br /><a href="./internal/sysinfo" target="_blank">(or open as text in a new page)</a>', elem_id="sysinfo_download")

                    with gr.Row():
                        with gr.Column(scale=1):
                            sysinfo_check_file = gr.File(label="Check system info for validity", type='binary')
                        with gr.Column(scale=1):
                            sysinfo_check_output = gr.HTML("", elem_id="sysinfo_validity")
                        with gr.Column(scale=100):
                            pass

                with gr.TabItem("Actions", id="actions", elem_id="settings_tab_actions"):
                    request_notifications = gr.Button(value='Request browser notifications', elem_id="request_notifications")
                    download_localization = gr.Button(value='Download localization template', elem_id="download_localization")
                    reload_script_bodies = gr.Button(value='Reload custom script bodies (No ui updates, No restart)', variant='secondary', elem_id="settings_reload_script_bodies")
                    with gr.Row():
                        unload_sd_model = gr.Button(value='Unload SD checkpoint to RAM', elem_id="sett_unload_sd_model")
                        reload_sd_model = gr.Button(value='Load SD checkpoint to VRAM from RAM', elem_id="sett_reload_sd_model")
                    with gr.Row():
                        list_models_btn = gr.Button(value='List loaded models', elem_id="sett_list_models")
                        unload_specific_model_btn = gr.Button(value='Unload specific model', elem_id="sett_unload_specific")
                        model_index_input = gr.Number(value=0, label="Model index", elem_id="model_index_input", precision=0, minimum=0)
                    with gr.Row():
                        force_memory_cleanup = gr.Button(value='Force Memory Cleanup (RAM)', elem_id="force_memory_cleanup")
                    with gr.Row():
                        calculate_all_checkpoint_hash = gr.Button(value='Calculate hash for all checkpoint', elem_id="calculate_all_checkpoint_hash")
                        calculate_all_checkpoint_hash_threads = gr.Number(value=1, label="Number of parallel calculations", elem_id="calculate_all_checkpoint_hash_threads", precision=0, minimum=1)

                with gr.TabItem("Licenses", id="licenses", elem_id="settings_tab_licenses"):
                    gr.HTML(shared.html("licenses.html"), elem_id="licenses")

            self.show_all_pages = gr.Button(value="Show all pages", elem_id="settings_show_all_pages")
            self.show_one_page = gr.Button(value="Show only one page", elem_id="settings_show_one_page", visible="hidden")
            self.show_one_page.click(lambda: None)

            self.search_input = gr.Textbox(value="", elem_id="settings_search", max_lines=1, placeholder="Search...", show_label=False)

            self.model_revision = gr.Textbox(elem_id="model_revision_token", value="0", visible="hidden", render=False)
            self.text_settings = gr.Textbox(elem_id="settings_json", value=opts.dumpjson(include_comments=False), visible="hidden", render=False)

            from modules import shared_options
            param_groups_payload = json.dumps({
                "setting_scheduler_params_selector": shared_options.SCHEDULER_PARAM_GROUPS,
                "setting_reforge_sampler_params_selector": shared_options.REFORGE_SAMPLER_PARAM_GROUPS,
            })
            gr.HTML(f'<div id="reforge_settings_param_groups" style="display:none" data-groups="{html.escape(param_groups_payload, quote=True)}"></div>')

            def call_func_and_return_text(func, text):
                def handler():
                    t = timer.Timer()
                    func()
                    t.record(text)

                    return f'{text} in {t.total:.1f}s'

                return handler
            
            def get_max_model_index():
                # Get maximum valid index, default to 0 if no models loaded
                return max(0, len(sd_models.model_data.loaded_sd_models) - 1)

            from modules import call_queue

            unload_sd_model.click(
                fn=call_queue.wrap_queued_call(sd_models.unload_model_weights),
                inputs=[],
                outputs=[self.result]
            )

            reload_sd_model.click(
                fn=call_queue.wrap_queued_call(sd_models.load_model_to_device),
                inputs=[],
                outputs=[self.result]
            )

            list_models_btn.click(
                fn=lambda: (sd_models.list_loaded_models(), gr.update(maximum=get_max_model_index())),
                inputs=[],
                outputs=[self.result, model_index_input]
            )

            unload_specific_model_btn.click(
                fn=call_queue.wrap_queued_call(sd_models.unload_specific_model),
                inputs=[model_index_input],
                outputs=[self.result]
            )

            force_memory_cleanup.click(
                fn=call_queue.wrap_queued_call(lambda: sd_models.force_memory_deallocation()),
                inputs=[],
                outputs=[self.result]
            )

            request_notifications.click(
                fn=lambda: None,
                inputs=[],
                outputs=[],
                _js='function(){}'
            )

            download_localization.click(
                fn=lambda: None,
                inputs=[],
                outputs=[],
                _js='download_localization'
            )

            def reload_scripts():
                scripts.reload_script_body_only()
                reload_javascript()  # need to refresh the html page

            reload_script_bodies.click(
                fn=reload_scripts,
                inputs=[],
                outputs=[]
            )

            restart_gradio.click(
                fn=shared.state.request_restart,
                _js='restart_reload',
                inputs=[],
                outputs=[],
            )

            def check_file(x):
                if x is None:
                    return ''

                if sysinfo.check(x.decode('utf8', errors='ignore')):
                    return 'Valid'

                return 'Invalid'

            sysinfo_check_file.change(
                fn=check_file,
                inputs=[sysinfo_check_file],
                outputs=[sysinfo_check_output],
            )

            def calculate_all_checkpoint_hash_fn(max_thread):
                checkpoints_list = sd_models.checkpoints_list.values()
                with ThreadPoolExecutor(max_workers=max_thread) as executor:
                    futures = [executor.submit(checkpoint.calculate_shorthash) for checkpoint in checkpoints_list]
                    completed = 0
                    for _ in as_completed(futures):
                        completed += 1
                        print(f"{completed} / {len(checkpoints_list)} ")
                    print("Finish calculating hash for all checkpoints")

            calculate_all_checkpoint_hash.click(
                fn=calculate_all_checkpoint_hash_fn,
                inputs=[calculate_all_checkpoint_hash_threads],
            )

        self.interface = settings_interface

    def refresh_dynamic_components(self, keys=None):
        if self.tab_layout is not None:
            # Extension tabs are registered after Settings is built.
            names = html.escape(json.dumps(shared.tab_names, ensure_ascii=False), quote=True)
            self.tab_layout.value = f'<div class="tab-layout" data-tabs="{names}"></div>'
        if not self.component_dict:
            return
        if self.component_snapshots is None:
            self.component_snapshots = {}
        target_keys = list(keys) if keys is not None else [
            k for k in self.component_dict
            if k in opts.data_labels and (
                callable(opts.data_labels[k].component_args)
                or getattr(opts.data_labels[k], "_html_fn", None) is not None
            )
        ]
        for k in target_keys:
            comp = self.component_dict.get(k)
            if comp is None or comp == self.dummy_component or k not in opts.data_labels:
                continue
            if keys is None and getattr(comp, "_deferred_full_choices", False):
                continue
            val, _raw_args, clean_args, cur_snap = _setting_snapshot(k)
            prev_snap = self.component_snapshots.get(k)
            if prev_snap == cur_snap:
                continue
            applied_args = dict(prev_snap[1]) if prev_snap is not None else {}
            if "choices" in clean_args and isinstance(comp, (gr.Dropdown, gr.CheckboxGroup, gr.Radio)):
                choices = clean_args["choices"]
                comp.choices = (
                    [tuple(c) if isinstance(c, (tuple, list)) else (str(c), c) for c in choices]
                    if choices
                    else []
                )
                if isinstance(comp, gr.Dropdown):
                    comp._value_description = (
                        f"one{' or more' if comp.multiselect else ''} of "
                        f"{[c[1] if isinstance(c, tuple) else c for c in comp.choices]}"
                    )
                applied_args["choices"] = _clone_snapshot_data(choices)
            if isinstance(comp, gr.Dropdown):
                for attr in ("allow_custom_value", "max_choices"):
                    if attr in clean_args:
                        setattr(comp, attr, clean_args[attr])
                        applied_args[attr] = _clone_snapshot_data(clean_args[attr])
            post_val = comp.postprocess(val) if hasattr(comp, "postprocess") else val
            if hasattr(post_val, "model_dump"):
                post_val = post_val.model_dump()
            comp.value = post_val
            new_snap = (_clone_snapshot_data(val), applied_args)
            self.component_snapshots[k] = new_snap
            comp._initial_setting_snapshot = new_snap

    def add_quicksettings(self):
        if self.component_snapshots is None:
            self.component_snapshots = {}
        from modules_forge import user_presets

        mode = opts.quicksettings_accordion
        panel = gr.Accordion("Quicksettings", open=mode == "Opened", elem_id="quicksettings_panel") if mode in ("Opened", "Closed") else nullcontext()
        with panel, gr.Row(elem_id="quicksettings", variant="compact") as quicksettings_row:
            if getattr(opts, "quicksettings_show_presets_bar", True):
                user_presets.create_quick_bar(with_editor=False)
            for _i, k, _item in sorted(self.quicksettings_list, key=lambda x: self.quicksettings_names.get(x[1], x[0])):
                component = create_setting_component(k, is_quicksettings=True)
                self.component_dict[k] = component
                self.component_snapshots[k] = getattr(component, "_initial_setting_snapshot", None)
        root = gr.context.Context.root_block
        for comp in (self.model_revision, self.text_settings):
            if comp is not None and (root is None or getattr(comp, "_id", None) not in root.blocks):
                comp.render()
        return quicksettings_row
    
    def add_functionality(self, demo, load_hooks=None):
        def in_demo(comp):
            return comp is not None and getattr(comp, "_id", None) in demo.blocks

        self._last_model_state = self._current_model_state()

        if not in_demo(self.model_revision):
            self.model_revision = gr.Textbox(elem_id="model_revision_token", value="0", visible="hidden")
        if not in_demo(self.text_settings):
            self.text_settings = gr.Textbox(elem_id="settings_json", value=opts.dumpjson(include_comments=False), visible="hidden")

        def _snapshot_key(key):
            return _setting_snapshot(key)[3]

        quick_keys = [k for _i, k, _item in self.quicksettings_list if k in self.component_dict and in_demo(self.component_dict[k])]
        quick_set = set(quick_keys)
        all_keys = [k for k in opts.data_labels.keys() if k in self.component_dict and in_demo(self.component_dict[k])]
        settings_keys = [k for k in all_keys if k not in quick_set]

        recorded_snapshots = self.component_snapshots or {}
        initial_snapshots = {
            k: (
                recorded_snapshots[k]
                if recorded_snapshots.get(k) is not None
                else getattr(self.component_dict[k], "_initial_setting_snapshot", None) or _snapshot_key(k)
            )
            for k in all_keys
        }
        initial_vals = {k: initial_snapshots[k][0] for k in all_keys}
        initial_args = {k: initial_snapshots[k][1] for k in all_keys}
        initial_json = opts.dumpjson(include_comments=False)
        max_session_states = 128
        session_states = OrderedDict()

        def _get_session_state(request):
            session_key = getattr(request, "session_hash", None) or "__default__"
            state = session_states.get(session_key)
            if state is not None:
                session_states.move_to_end(session_key)
                return state
            state = {"vals": {}, "args": {}, "json": initial_json}
            session_states[session_key] = state
            while len(session_states) > max_session_states:
                session_states.popitem(last=False)
            return state

        if in_demo(self.submit) and in_demo(self.result):
            model_dirs_status_comp = self.component_dict.get("model_dirs_status")
            include_dirs_status = (
                not getattr(shared.cmd_opts, "hide_ui_dir_config", False)
                and in_demo(model_dirs_status_comp)
                and model_dirs_status_comp != self.dummy_component
            )
            path_status_keys = ()
            if include_dirs_status:
                from modules import model_dirs, ui_tempdir
                path_status_keys = tuple(dict.fromkeys((
                    *model_dirs.ROLE_EXTRA_OPTS.values(),
                    "control_net_models_path",
                    "control_net_modules_path",
                    *ui_tempdir.OUTPUT_AND_TEMP_DIR_OPTIONS,
                )))

            def _on_settings_submit(request: Optional[gr.Request], *args):
                before_paths = tuple(opts.data.get(k, "") for k in path_status_keys) if include_dirs_status else ()
                try:
                    text_settings, result = self.run_settings(*args)
                    model_rev = self.next_model_revision()
                except Exception as e:
                    errors.display(e, "applying settings")
                    if include_dirs_status:
                        return gr.update(), f"<div class='error'>{html.escape(str(e))}</div>", gr.skip(), gr.skip()
                    return gr.update(), f"<div class='error'>{html.escape(str(e))}</div>", gr.skip()

                status_update = gr.skip()
                if include_dirs_status:
                    after_paths = tuple(opts.data.get(k, "") for k in path_status_keys)
                    if after_paths != before_paths:
                        from modules import model_dirs
                        status_update = model_dirs.status_html(force_refresh=True)

                if getattr(request, "session_hash", None):
                    state = _get_session_state(request)
                    for key, submitted_val, comp in zip(opts.data_labels.keys(), args, self.components):
                        if comp == self.dummy_component or key not in initial_vals:
                            continue
                        if getattr(opts.data_labels[key], "_html_fn", None) is not None:
                            continue
                        cur_val = _setting_ui_value(key)
                        if from_ui_value(key, submitted_val) == from_ui_value(key, cur_val):
                            state["vals"][key] = _clone_snapshot_data(cur_val)
                    if include_dirs_status and isinstance(status_update, str):
                        state["vals"]["model_dirs_status"] = status_update
                    if isinstance(text_settings, str):
                        state["json"] = opts.dumpjson(include_comments=False)

                if include_dirs_status:
                    return text_settings, result, model_rev, status_update
                return text_settings, result, model_rev

            submit_outputs = [self.text_settings, self.result, self.model_revision]
            if include_dirs_status:
                submit_outputs.append(model_dirs_status_comp)
            # The layout is a client-side draft. Use the existing two settings,
            # including their normal Apply, freeze and reload semantics.
            layout_js = None
            if in_demo(self.tab_layout):
                keys = list(opts.data_labels)
                order_index, hidden_index = keys.index("ui_tab_order"), keys.index("hidden_tabs")
                layout_js = f"(...args) => reforgeTabSettings(args, {order_index}, {hidden_index})"
            self.submit.click(
                fn=_on_settings_submit,
                inputs=self.components,
                outputs=submit_outputs,
                _js=layout_js,
            )

        model_refresh_keys = {
            "sd_model_checkpoint",
            "sd_checkpoint_load_mode",
            "sd_vae",
            "sd_text_encoder",
            "sd_text_encoder_show_checkpoints",
            "dit_checkpoints",
            "attention_kernel",
            "family_accordion_state",
        }
        full_progress_keys = {"sd_model_checkpoint", "sd_vae", "sd_text_encoder", "sd_checkpoint_load_mode"}
        for _i, k, _item in self.quicksettings_list:
            component = self.component_dict.get(k)
            if not in_demo(component):
                continue
            info = opts.data_labels[k]

            if isinstance(component, gr.Textbox):
                methods = [component.submit, component.blur]
            elif hasattr(component, 'release'):
                methods = [component.release]
            elif getattr(component, 'multiselect', False) and hasattr(component, 'input'):
                methods = [component.input]
            else:
                methods = [component.change]

            triggers_model = k in model_refresh_keys
            prog_mode = "full" if k in full_progress_keys else (info.refresh is not None)
            for method in methods:
                if triggers_model:
                    method(
                        fn=lambda value, k=k: (*self.run_settings_single(value, key=k), self.next_model_revision()),
                        inputs=[component],
                        outputs=[component, self.text_settings, self.model_revision],
                        show_progress=prog_mode,
                    )
                else:
                    method(
                        fn=lambda value, k=k: self.run_settings_single(value, key=k),
                        inputs=[component],
                        outputs=[component, self.text_settings],
                        show_progress=prog_mode,
                    )

        video_codec = self.component_dict.get("video_codec")
        video_crf = self.component_dict.get("video_crf")
        video_profile = self.component_dict.get("video_profile")
        if in_demo(video_codec) and in_demo(video_crf) and in_demo(video_profile):
            gr.on(
                triggers=[video_codec.change, video_crf.change],
                fn=None,
                inputs=[video_codec, video_crf],
                outputs=[video_profile],
                js='(codec, crf) => ({__type__: "update", visible: codec === "h264" ? true : "hidden", interactive: crf > 0})',
                queue=False,
                show_progress="hidden",
            )

        ckpt_comp = self.component_dict.get('sd_model_checkpoint')
        if in_demo(ckpt_comp):
            dummy_comp = self.dummy_component if in_demo(self.dummy_component) else gr.Textbox(visible=False)
            button_set_checkpoint = gr.Button('Change checkpoint', elem_id='change_checkpoint', visible=False)
            button_set_checkpoint.click(
                fn=lambda value, _: (*self.run_settings_single(value, key='sd_model_checkpoint'), self.next_model_revision()),
                _js="function(v){ var res = desiredCheckpointName; desiredCheckpointName = ''; return [res || v, null]; }",
                inputs=[ckpt_comp, dummy_comp],
                outputs=[ckpt_comp, self.text_settings, self.model_revision],
                show_progress="full",
            )

        def _sync_keys(keys_list, include_json=False, request: Optional[gr.Request] = None):
            state = _get_session_state(request)
            values = []
            for key in keys_list:
                cur_val, cur_args = _snapshot_key(key)
                known_val = state["vals"].get(key, initial_vals[key])
                known_args = state["args"].get(key, initial_args[key])
                val_changed = cur_val != known_val
                args_changed = cur_args != known_args
                if val_changed:
                    state["vals"][key] = _clone_snapshot_data(cur_val)
                    state["args"][key] = _clone_snapshot_data(cur_args)
                    values.append(gr.update(value=cur_val, **cur_args))
                elif args_changed:
                    state["args"][key] = _clone_snapshot_data(cur_args)
                    values.append(gr.update(**cur_args))
                else:
                    values.append(gr.skip())
            if include_json:
                cur_json = opts.dumpjson(include_comments=False)
                if cur_json != state["json"]:
                    state["json"] = cur_json
                    values.append(cur_json)
                else:
                    values.append(gr.skip())
            return values[0] if len(values) == 1 else values

        # If the UI was built during a stalled scan, populate an already open
        # session from the recovered snapshot on focus, without any disk scan.
        from modules import catalog_scan
        if in_demo(ckpt_comp) and catalog_scan.recovery_pending("checkpoint"):
            def sync_recovered_checkpoints(request: Optional[gr.Request]):
                return _sync_keys(["sd_model_checkpoint"], request=request)

            ckpt_comp.focus(fn=sync_recovered_checkpoints, inputs=[], outputs=[ckpt_comp], queue=False, show_progress=False)

        include_text_settings = in_demo(self.text_settings)
        quick_outputs = [self.component_dict[k] for k in quick_keys] + ([self.text_settings] if include_text_settings else [])

        if quick_outputs:
            def _on_demo_load(request: Optional[gr.Request] = None):
                return _sync_keys(quick_keys, include_json=include_text_settings, request=request)

            if load_hooks is not None:
                load_hooks.append({
                    "fn": _on_demo_load,
                    "inputs": [],
                    "outputs": quick_outputs,
                    "takes_request": True,
                })
            else:
                demo.load(
                    fn=_on_demo_load,
                    inputs=[],
                    outputs=quick_outputs,
                    queue=False,
                    show_progress="hidden",
                    show_progress_on=self.text_settings if include_text_settings else None,
                )

        settings_outputs = [self.component_dict[k] for k in settings_keys] + ([self.text_settings] if include_text_settings else [])
        if settings_outputs and getattr(self.settings_tab, '_id', None) in demo.blocks:
            def _on_settings_select(request: Optional[gr.Request] = None):
                return _sync_keys(settings_keys, include_json=include_text_settings, request=request)

            self.settings_tab.select(
                fn=_on_settings_select,
                inputs=[],
                outputs=settings_outputs,
                queue=False,
                show_progress="hidden",
                show_progress_on=self.text_settings if include_text_settings else None,
            )

    def search(self, text):
        print(text)

        return [gr.update(visible=text in (comp.label or "")) for comp in self.components]
