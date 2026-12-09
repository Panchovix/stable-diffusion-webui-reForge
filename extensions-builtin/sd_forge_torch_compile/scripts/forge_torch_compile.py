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


def _normalize_values(values):
    vals = list(values[:len(_COMPILE_KEYS)])
    if len(vals) >= 7:
        opts_list = vals[6]
        vals[6] = list(opts_list) if opts_list is not None else []
    if len(vals) >= 8:
        vals[7] = bool(vals[7])
    return tuple(vals)


class TorchCompileForForge(scripts.Script):
    sorting_priority = 18

    def __init__(self):
        super().__init__()
        self._last_synced = self._read_opts_tuple()

    def title(self):
        return "torch.compile"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def _read_opts_tuple(self):
        opts = getattr(shared, "opts", None)
        if opts is None:
            return ("Command line", "Command line", "Command line", "Command line", "Command line", "Command line", [], False)
        return tuple(
            list(getattr(opts, k, []) or []) if k == "torch_compile_options"
            else bool(getattr(opts, k, False)) if k == "torch_compile_eager"
            else getattr(opts, k, "Command line")
            for k in _COMPILE_KEYS
        )

    def _apply_to_opts(self, vals, save=False):
        from modules import initialize_util

        opts = shared.opts
        changed = []
        for k, v in zip(_COMPILE_KEYS, vals):
            if opts.set(k, list(v) if k == "torch_compile_options" else v, run_callbacks=False):
                changed.append(k)
        if "torch_compile" in changed:
            initialize_util.reload_model_for_compile_change()
        if save and not getattr(shared.cmd_opts, "freeze_settings", False):
            try:
                opts.save(shared.config_filename)
            except RuntimeError:
                pass
        self._last_synced = _normalize_values(vals)
        return changed

    def ui(self, *args, **kwargs):
        self._last_synced = self._read_opts_tuple()
        with gr.Accordion(open=False, label=self.title()):
            with gr.Row():
                compile_enable = gr.Dropdown(
                    label="Enable",
                    choices=["Command line", "on", "off"],
                    value=lambda: getattr(getattr(shared, "opts", None), "torch_compile", "Command line"),
                    elem_id=self.elem_id("torch_compile_enable"),
                )
                compile_mode = gr.Dropdown(
                    label="Mode",
                    choices=["Command line", "default", "lite", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                    value=lambda: getattr(getattr(shared, "opts", None), "torch_compile_mode", "Command line"),
                    elem_id=self.elem_id("torch_compile_mode"),
                )
                compile_backend = gr.Dropdown(
                    label="Backend",
                    choices=["Command line", "inductor", "cudagraphs"],
                    value=lambda: getattr(getattr(shared, "opts", None), "torch_compile_backend", "Command line"),
                    elem_id=self.elem_id("torch_compile_backend"),
                )
            with gr.Row():
                compile_cudagraphs = gr.Dropdown(
                    label="CUDA graphs",
                    choices=["Command line", "on", "off"],
                    value=lambda: getattr(getattr(shared, "opts", None), "torch_compile_cudagraphs", "Command line"),
                    elem_id=self.elem_id("torch_compile_cudagraphs"),
                )
                compile_static = gr.Dropdown(
                    label="Static shapes",
                    choices=["Command line", "on", "off"],
                    value=lambda: getattr(getattr(shared, "opts", None), "torch_compile_static", "Command line"),
                    elem_id=self.elem_id("torch_compile_static"),
                )
                compile_emulate = gr.Dropdown(
                    label="Emulate precision casts",
                    choices=["Command line", "Automatic", "on", "off"],
                    value=lambda: getattr(getattr(shared, "opts", None), "torch_compile_emulate_precision_casts", "Command line"),
                    elem_id=self.elem_id("torch_compile_emulate"),
                )
            with gr.Row():
                compile_options = gr.CheckboxGroup(
                    label="Inductor options",
                    choices=["epilogue_fusion", "max_autotune", "fallback_random", "shape_padding", "trace.enabled", "trace.graph_diagram"],
                    value=lambda: list(getattr(getattr(shared, "opts", None), "torch_compile_options", None) or []),
                    elem_id=self.elem_id("torch_compile_options"),
                )
                compile_eager = gr.Checkbox(
                    label="Run eager for this generation",
                    value=lambda: bool(getattr(getattr(shared, "opts", None), "torch_compile_eager", False)),
                    elem_id=self.elem_id("torch_compile_eager"),
                )
            with gr.Row():
                save_btn = gr.Button(value="Apply & Save as default", size="sm")
                status = gr.HTML("")

            controls = [
                compile_enable,
                compile_mode,
                compile_backend,
                compile_cudagraphs,
                compile_static,
                compile_emulate,
                compile_options,
                compile_eager,
            ]

            def on_save(*vals):
                changed = self._apply_to_opts(_normalize_values(vals), save=True)
                msg = f"Saved ({', '.join(changed)})" if changed else "Saved (no changes)"
                return f"<span style='font-size:0.9em; opacity:0.85'>{msg}</span>"

            save_btn.click(fn=on_save, inputs=controls, outputs=[status])

        return controls

    def process(self, p, *script_args):
        if len(script_args) < len(_COMPILE_KEYS):
            return
        vals = _normalize_values(script_args)
        if vals == self._last_synced:
            return
        changed = []
        opts = shared.opts
        for k, v, prev in zip(_COMPILE_KEYS, vals, self._last_synced):
            if v != prev:
                if opts.set(k, list(v) if k == "torch_compile_options" else v, run_callbacks=False):
                    changed.append(k)
        self._last_synced = vals
        if "torch_compile" in changed:
            from modules import initialize_util
            initialize_util.reload_model_for_compile_change()
