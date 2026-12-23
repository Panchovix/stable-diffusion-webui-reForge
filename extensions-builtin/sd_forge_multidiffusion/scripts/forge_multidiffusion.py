import weakref

import gradio as gr
from modules import scripts
from modules.infotext_utils import PasteField

from lib_multidiffusion.tiled_diffusion import TiledDiffusion


PASSES = ("Both passes", "First pass only", "Hires pass only")


def opTiledDiffusion(*args, **kwargs):
    # Keep the public entry point, but never share mutable tile buffers between jobs.
    return TiledDiffusion().apply(*args, **kwargs)


def _pass_mode(value):
    return value if value in PASSES else PASSES[0]


def _select_pass(unet, p, hires):
    # Native Hires reuses the base patcher. Keep upstream wrappers active
    # on both passes without retaining a completed processing job.
    job = weakref.ref(p)
    tiled = unet.model_options['model_function_wrapper']
    previous = tiled.prev_wrapper

    def run(model, args):
        current = job()
        if current is not None and bool(getattr(current, 'is_hr_pass', False)) == hires:
            return tiled(model, args)
        if previous is not None:
            return previous(model, args)
        return model(args['input'], args['timestep'], **args['c'])

    unet.set_model_unet_function_wrapper(run)


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


class MultiDiffusionForForge(scripts.Script):
    sorting_priority = 16
    supports_native_gallery = True

    def title(self):
        return "MultiDiffusion Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img=False):
        tab = 'img2img' if is_img2img else 'txt2img'
        prefix = f'{tab}_multidiffusion'
        default_dit_global_rope = not is_img2img
        with gr.Accordion(open=False, label=self.title(), elem_id=prefix):
            with gr.Row():
                enabled = gr.Checkbox(label='Enabled', value=False)
                dit_global_rope = gr.Checkbox(label='DiT Global RoPE', value=default_dit_global_rope)
            apply_to = gr.Radio(label="Apply to", choices=list(PASSES), value=PASSES[0],
                                elem_id=f'{prefix}_passes', visible=not is_img2img)
            method = gr.Radio(
                label='Method',
                choices=['MultiDiffusion', 'Mixture of Diffusers', 'SpotDiffusion'],
                value='Mixture of Diffusers',
            )
            with gr.Row():
                tile_width = gr.Slider(label='Tile Width', elem_id=f'{prefix}_width', minimum=16, maximum=8192, step=16, value=768)
                tile_height = gr.Slider(label='Tile Height', elem_id=f'{prefix}_height', minimum=16, maximum=8192, step=16, value=768)
            with gr.Row():
                tile_overlap = gr.Slider(label='Tile Overlap', elem_id=f'{prefix}_overlap', minimum=0, maximum=2048, step=32, value=64)
                tile_batch_size = gr.Slider(label='Tile Batch Size', elem_id=f'{prefix}_batch', minimum=1, maximum=8192, step=1, value=4)
            copy_size = gr.Button('Use input image size' if is_img2img else 'Use first pass size',
                                  elem_id=f'{prefix}_copy', size='sm')
            copy_size.click(fn=None, js=f"(w,h) => multidiffusionSize('{tab}',w,h)",
                            inputs=[tile_width, tile_height], outputs=[tile_width, tile_height])
            gr.HTML(value=f'<div id="{prefix}_grid" title="Estimated before model-specific latent alignment" aria-live="polite"></div>')
            for control in (tile_width, tile_height, tile_overlap, tile_batch_size, apply_to):
                control.change(fn=None, inputs=[], outputs=[],
                               js=f"() => requestAnimationFrame(() => updateMultidiffusionGrid('{tab}'))")
            with gr.Row():
                shift_method = gr.Radio(
                    label='Shift Method (SpotDiffusion)',
                    choices=['random', 'sorted', 'fibonacci'],
                    value='random',
                    visible=True,
                )

        self.infotext_fields = [
            PasteField(enabled, lambda d: _parse_bool(d.get("multidiffusion_enabled", False))),
            PasteField(method, lambda d: d.get("multidiffusion_method", "Mixture of Diffusers")),
            PasteField(tile_width, "multidiffusion_tile_width"),
            PasteField(tile_height, "multidiffusion_tile_height"),
            PasteField(tile_overlap, "multidiffusion_tile_overlap"),
            PasteField(tile_batch_size, "multidiffusion_tile_batch_size"),
            PasteField(shift_method, lambda d: d.get("multidiffusion_shift_method", "random")),
            PasteField(dit_global_rope, lambda d, default=default_dit_global_rope: _parse_bool(d.get("multidiffusion_dit_global_rope", default))),
            PasteField(apply_to, lambda d: _pass_mode(d.get("multidiffusion_apply_to"))),
        ]

        return enabled, method, tile_width, tile_height, tile_overlap, tile_batch_size, shift_method, dit_global_rope, apply_to

    def process_before_every_sampling(self, p, *script_args, **kwargs):
        if len(script_args) < 7:
            return
        enabled, method, tile_width, tile_height, tile_overlap, tile_batch_size, shift_method = script_args[:7]
        default_dit_global_rope = not bool(getattr(self, "is_img2img", False))
        dit_global_rope = _parse_bool(script_args[7]) if len(script_args) > 7 else default_dit_global_rope

        if not _parse_bool(enabled):
            return

        from modules_forge import native_pipeline

        mode = _pass_mode(script_args[8] if len(script_args) > 8 and not self.is_img2img else None)
        gallery = kwargs.get('native_gallery', False)
        hr = gallery or getattr(p, 'is_hr_pass', False)
        shared_passes = not hr and getattr(p, 'enable_hr', False) and native_pipeline.applies(p.sd_model)
        if mode != PASSES[0] and not shared_passes and hr != (mode == PASSES[2]):
            return

        unet = p.sd_model.forge_objects.unet.clone()

        unet.model_options['tiled_diffusion_shift_method'] = shift_method
        seeds = getattr(p, 'seeds', None)
        raw_seed = seeds[0] if seeds else getattr(p, 'seed', 0)
        unet.model_options['tiled_diffusion_seed'] = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else 0
        unet.model_options['tiled_diffusion_dit_global_rope'] = bool(dit_global_rope)

        unet = opTiledDiffusion(unet, method, tile_width, tile_height, tile_overlap, tile_batch_size)[0]
        if shared_passes and mode != PASSES[0]:
            _select_pass(unet, p, mode == PASSES[2])

        p.sd_model.forge_objects.unet = unet

        if not self.is_img2img:
            p.extra_generation_params["multidiffusion_apply_to"] = mode
        p.extra_generation_params.update(dict(
            multidiffusion_enabled=True,
            multidiffusion_method=method,
            multidiffusion_tile_width=tile_width,
            multidiffusion_tile_height=tile_height,
            multidiffusion_tile_overlap=tile_overlap,
            multidiffusion_tile_batch_size=tile_batch_size,
            multidiffusion_shift_method=shift_method if method == "SpotDiffusion" else None,
            multidiffusion_dit_global_rope=bool(dit_global_rope),
        ))

        return