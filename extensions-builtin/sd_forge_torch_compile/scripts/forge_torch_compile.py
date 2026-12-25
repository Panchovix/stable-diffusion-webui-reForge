import gradio as gr

from modules import scripts, shared

_COMPILE_KEYS = (
    "torch_compile",
    "torch_compile_mode",
    "torch_compile_backend",
    "torch_compile_cudagraphs",
    "torch_compile_static",
    "torch_compile_emulate_precision_casts",
    "torch_compile_options",
    "torch_compile_eager",
)

_MODE_CHOICES = (
    "Off",
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
    "lite",
)
_BACKEND_CHOICES = ("inductor", "cudagraphs")
_EMULATE_CHOICES = ("Auto", "On", "Off")
_OPTION_CHOICES = (
    "epilogue_fusion",
    "max_autotune",
    "fallback_random",
    "shape_padding",
    "trace.enabled",
    "trace.graph_diagram",
)

_EMULATE_UI_TO_OPT = {
    "Auto": "Automatic",
    "On": "on",
    "Off": "off",
}

_UI_CONTROL_COUNT = 7


def _normalize_ui_values(values):
    vals = list(values[:_UI_CONTROL_COUNT])
    mode_val = vals[0] if len(vals) > 0 and vals[0] in _MODE_CHOICES else "Off"
    backend_val = vals[1] if len(vals) > 1 and vals[1] in _BACKEND_CHOICES else "inductor"
    emulate_val = vals[2] if len(vals) > 2 and vals[2] in _EMULATE_CHOICES else "Auto"
    static_val = bool(vals[3]) if len(vals) > 3 else False
    cudagraphs_val = bool(vals[4]) if len(vals) > 4 else False
    eager_val = bool(vals[5]) if len(vals) > 5 else False
    raw_opts = vals[6] if len(vals) > 6 and vals[6] is not None else []
    opts_val = [x for x in raw_opts if x in _OPTION_CHOICES]
    return (mode_val, backend_val, emulate_val, static_val, cudagraphs_val, eager_val, opts_val)


class TorchCompileForForge(scripts.Script):
    sorting_priority = 18

    def __init__(self):
        super().__init__()
        self._last_synced = self._read_ui_tuple()

    def title(self):
        return "torch.compile"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def _read_ui_tuple(self, cmd_args=None):
        if getattr(shared, "opts", None) is None:
            return ("Off", "inductor", "Auto", False, False, False, [])
        from modules_forge import args_parser, torch_compile

        if cmd_args is None:
            cmd_args = args_parser.args
        cfg = torch_compile.settings(cmd_args)
        enabled = torch_compile.wanted(None, cmd_args)
        mode_val = cfg.mode if enabled else "Off"
        if mode_val not in _MODE_CHOICES:
            mode_val = "default" if enabled else "Off"
        backend_val = cfg.backend if cfg.backend in _BACKEND_CHOICES else "inductor"
        emulate_val = (
            "Auto"
            if cfg.emulate_precision_casts is None
            else ("On" if cfg.emulate_precision_casts else "Off")
        )
        return (
            mode_val,
            backend_val,
            emulate_val,
            bool(cfg.static),
            bool(cfg.cudagraphs),
            bool(torch_compile.eager_option()),
            list(cfg.options),
        )

    def _ui_to_opt_updates(self, vals, prev=None):
        mode_val, backend_val, emulate_val, static_val, cudagraphs_val, eager_val, opts_val = vals
        updates = {}
        if prev is None or mode_val != prev[0]:
            if mode_val == "Off":
                updates["torch_compile"] = "off"
            else:
                updates["torch_compile"] = "on"
                updates["torch_compile_mode"] = mode_val
        if prev is None or backend_val != prev[1]:
            updates["torch_compile_backend"] = backend_val
        if prev is None or emulate_val != prev[2]:
            updates["torch_compile_emulate_precision_casts"] = _EMULATE_UI_TO_OPT[emulate_val]
        if prev is None or static_val != prev[3]:
            updates["torch_compile_static"] = "on" if static_val else "off"
        if prev is None or cudagraphs_val != prev[4]:
            updates["torch_compile_cudagraphs"] = "on" if cudagraphs_val else "off"
        if prev is None or eager_val != prev[5]:
            updates["torch_compile_eager"] = bool(eager_val)
        if prev is None or opts_val != prev[6]:
            updates["torch_compile_options"] = list(opts_val)
        return updates

    def _apply_updates(self, updates, save=False):
        from modules import initialize_util
        from modules_forge import args_parser, torch_compile

        opts = shared.opts
        was_wanted = torch_compile.wanted(None, args_parser.args)
        changed = []
        for k, v in updates.items():
            val = list(v) if k == "torch_compile_options" else v
            if opts.set(k, val, run_callbacks=False):
                changed.append(k)
        if torch_compile.wanted(None, args_parser.args) != was_wanted:
            initialize_util.reload_model_for_compile_change()
        if save and not getattr(shared.cmd_opts, "freeze_settings", False):
            try:
                opts.save(shared.config_filename)
            except RuntimeError:
                pass
        return changed

    def _reset_to_cli_defaults(self, save=True):
        updates = {
            "torch_compile": "Command line",
            "torch_compile_mode": "Command line",
            "torch_compile_backend": "Command line",
            "torch_compile_cudagraphs": "Command line",
            "torch_compile_static": "Command line",
            "torch_compile_emulate_precision_casts": "Command line",
            "torch_compile_options": [],
            "torch_compile_eager": False,
        }
        changed = self._apply_updates(updates, save=save)
        refreshed = self._read_ui_tuple()
        self._last_synced = refreshed
        return refreshed, changed

    def ui(self, *args, **kwargs):
        init_vals = self._read_ui_tuple()
        self._last_synced = init_vals
        init_mode, init_backend, init_emulate, init_static, init_cudagraphs, init_eager, init_options = init_vals

        with gr.Accordion(open=False, label=self.title()):
            with gr.Row():
                compile_mode = gr.Dropdown(
                    label="Mode",
                    choices=list(_MODE_CHOICES),
                    value=init_mode,
                    elem_id=self.elem_id("torch_compile_mode"),
                )
                compile_backend = gr.Radio(
                    label="Backend",
                    choices=list(_BACKEND_CHOICES),
                    value=init_backend,
                    elem_id=self.elem_id("torch_compile_backend"),
                )
                compile_emulate = gr.Radio(
                    label="Emulate precision casts",
                    choices=list(_EMULATE_CHOICES),
                    value=init_emulate,
                    elem_id=self.elem_id("torch_compile_emulate"),
                )
            with gr.Row():
                compile_static = gr.Checkbox(
                    label="Static shapes",
                    value=init_static,
                    elem_id=self.elem_id("torch_compile_static"),
                )
                compile_cudagraphs = gr.Checkbox(
                    label="CUDA graphs",
                    value=init_cudagraphs,
                    elem_id=self.elem_id("torch_compile_cudagraphs"),
                )
                compile_eager = gr.Checkbox(
                    label="Run eager for this generation",
                    value=init_eager,
                    elem_id=self.elem_id("torch_compile_eager"),
                )
            with gr.Row():
                compile_options = gr.CheckboxGroup(
                    label="Inductor options",
                    choices=list(_OPTION_CHOICES),
                    value=list(init_options),
                    elem_id=self.elem_id("torch_compile_options"),
                )
            gr.Markdown(
                "<div style='font-size:0.85em; opacity:0.8; line-height:1.4'>"
                "<b>Mode:</b> <code>default</code> balanced; "
                "<code>max-autotune-no-cudagraphs</code> fastest with SageAttention / <code>--cuda-malloc</code> (slower first compile); "
                "<code>max-autotune</code> / <code>reduce-overhead</code> use CUDA graphs only if checked and SageAttention is off; "
                "<code>lite</code> fastest compile, minimal speedup.<br>"
                "<b>Static shapes:</b> faster compile and kernels when resolution and batch stay fixed (recompiles on shape change). "
                "<b>Emulate precision casts:</b> <code>Auto</code> follows the model family (on for Flux.2 Klein). "
                "Partially offloaded (<code>lowvram</code>) models automatically run eager (check <code>Compile:</code> in PNG info)."
                "</div>"
            )
            with gr.Row():
                save_btn = gr.Button(value="Apply & Save as default", size="sm")
                reset_btn = gr.Button(value="Reset to CLI defaults", size="sm")
                status = gr.HTML("")

            controls = [
                compile_mode,
                compile_backend,
                compile_emulate,
                compile_static,
                compile_cudagraphs,
                compile_eager,
                compile_options,
            ]
            for ctrl in controls:
                ctrl.do_not_save_to_config = True

            def on_save(*vals):
                norm = _normalize_ui_values(vals)
                changed = self._apply_updates(self._ui_to_opt_updates(norm, prev=None), save=True)
                self._last_synced = norm
                msg = f"Saved ({', '.join(changed)})" if changed else "Saved (no changes)"
                return f"<span style='font-size:0.9em; opacity:0.85'>{msg}</span>"

            def on_reset():
                refreshed, _changed = self._reset_to_cli_defaults(save=True)
                return (*refreshed, "<span style='font-size:0.9em; opacity:0.85'>Reset to CLI defaults</span>")

            save_btn.click(fn=on_save, inputs=controls, outputs=[status])
            reset_btn.click(fn=on_reset, inputs=[], outputs=[*controls, status])

        return controls

    def process(self, p, *script_args):
        if len(script_args) < _UI_CONTROL_COUNT:
            return
        vals = _normalize_ui_values(script_args)
        if vals == self._last_synced:
            return
        updates = self._ui_to_opt_updates(vals, prev=self._last_synced)
        self._apply_updates(updates, save=False)
        self._last_synced = vals
