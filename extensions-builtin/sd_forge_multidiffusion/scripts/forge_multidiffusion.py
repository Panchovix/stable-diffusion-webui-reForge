import gradio as gr
from modules import scripts
from modules.infotext_utils import PasteField

from lib_multidiffusion.tiled_diffusion import TiledDiffusion


opTiledDiffusion = TiledDiffusion().apply


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


class MultiDiffusionForForge(scripts.Script):
    sorting_priority = 16

    def title(self):
        return "MultiDiffusion Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with gr.Accordion(open=False, label=self.title()):
            with gr.Row():
                enabled = gr.Checkbox(label='Enabled', value=False)
                dit_global_rope = gr.Checkbox(label='DiT Global RoPE', value=True)
            method = gr.Radio(
                label='Method',
                choices=['MultiDiffusion', 'Mixture of Diffusers', 'SpotDiffusion'],
                value='Mixture of Diffusers',
            )
            with gr.Row():
                tile_width = gr.Slider(label='Tile Width', minimum=16, maximum=8192, step=16, value=768)
                tile_height = gr.Slider(label='Tile Height', minimum=16, maximum=8192, step=16, value=768)
            with gr.Row():
                tile_overlap = gr.Slider(label='Tile Overlap', minimum=0, maximum=2048, step=32, value=64)
                tile_batch_size = gr.Slider(label='Tile Batch Size', minimum=1, maximum=8192, step=1, value=4)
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
            PasteField(dit_global_rope, lambda d: _parse_bool(d.get("multidiffusion_dit_global_rope", True))),
        ]

        return enabled, method, tile_width, tile_height, tile_overlap, tile_batch_size, shift_method, dit_global_rope

    def process_before_every_sampling(self, p, *script_args, **kwargs):
        if len(script_args) < 7:
            return
        enabled, method, tile_width, tile_height, tile_overlap, tile_batch_size, shift_method = script_args[:7]
        dit_global_rope = script_args[7] if len(script_args) > 7 else True

        if not _parse_bool(enabled):
            return

        unet = p.sd_model.forge_objects.unet.clone()

        unet.model_options['tiled_diffusion_shift_method'] = shift_method
        seeds = getattr(p, 'seeds', None)
        raw_seed = seeds[0] if seeds else getattr(p, 'seed', 0)
        unet.model_options['tiled_diffusion_seed'] = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else 0
        unet.model_options['tiled_diffusion_dit_global_rope'] = bool(dit_global_rope)

        unet = opTiledDiffusion(unet, method, tile_width, tile_height, tile_overlap, tile_batch_size)[0]

        p.sd_model.forge_objects.unet = unet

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