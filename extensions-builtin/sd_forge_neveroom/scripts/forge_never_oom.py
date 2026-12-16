import gradio as gr
import torch
import modules.devices as devices

from modules import scripts
from comfy import model_management
from modules_forge import forge_memory

_unet_neveroom_active = False
_original_vram_state = None


class NeverOOMForForge(scripts.Script):
    sorting_priority = 18

    @property
    def previous_unet_enabled(self):
        return _unet_neveroom_active

    @previous_unet_enabled.setter
    def previous_unet_enabled(self, value):
        global _unet_neveroom_active
        _unet_neveroom_active = bool(value)

    @property
    def original_vram_state(self):
        return model_management.vram_state if _original_vram_state is None else _original_vram_state

    @original_vram_state.setter
    def original_vram_state(self, value):
        global _original_vram_state
        _original_vram_state = value

    def title(self):
        return "Never OOM Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    """
    The following two functions are pulled directly from
    pkuliyi2015/multidiffusion-upscaler-for-automatic1111
    """
    def get_rcmd_enc_tsize(self):
        if torch.cuda.is_available() and getattr(devices.device, "type", None) == "cuda":
            total_memory = torch.cuda.get_device_properties(devices.device).total_memory // 2**20
            if   total_memory > 16*1000: ENCODER_TILE_SIZE = 3072
            elif total_memory > 12*1000: ENCODER_TILE_SIZE = 2048
            elif total_memory >  8*1000: ENCODER_TILE_SIZE = 1536
            else:                        ENCODER_TILE_SIZE = 960
        else:                            ENCODER_TILE_SIZE = 512
        return ENCODER_TILE_SIZE

    def get_rcmd_dec_tsize(self):
        if torch.cuda.is_available() and getattr(devices.device, "type", None) == "cuda":
            total_memory = torch.cuda.get_device_properties(devices.device).total_memory // 2**20
            if   total_memory > 30*1000: DECODER_TILE_SIZE = 256
            elif total_memory > 16*1000: DECODER_TILE_SIZE = 192
            elif total_memory > 12*1000: DECODER_TILE_SIZE = 128
            elif total_memory >  8*1000: DECODER_TILE_SIZE = 96
            else:                        DECODER_TILE_SIZE = 64
        else:                            DECODER_TILE_SIZE = 64
        return DECODER_TILE_SIZE

    def ui(self, *args, **kwargs):
        with gr.Accordion(open=False, label=self.title()):
            unet_enabled = gr.Checkbox(label='Enabled for UNet (always maximize offload)', value=False)
            vae_enabled = gr.Checkbox(label='Enabled for VAE (always tiled)', value=False)
            encoder_tile_size = gr.Slider(label='Encoder Tile Size', minimum=256, maximum=4096, step=16, value=self.get_rcmd_enc_tsize())
            decoder_tile_size = gr.Slider(label='Decoder Tile Size', minimum=48,  maximum=512,  step=16, value=self.get_rcmd_dec_tsize())
        return unet_enabled, vae_enabled, encoder_tile_size, decoder_tile_size

    def process(self, p, *script_args, **kwargs):
        global _unet_neveroom_active, _original_vram_state
        unet_enabled, vae_enabled, encoder_tile_size, decoder_tile_size = script_args
        unet_enabled = bool(unet_enabled)

        if unet_enabled:
            print('NeverOOM Enabled for UNet (always maximize offload)')

        if vae_enabled:
            print('NeverOOM Enabled for VAE (always tiled)')
            print('With tile sizes')
            print(f'Encode:\t x:{encoder_tile_size}\t y:{encoder_tile_size}')
            print(f'Decode:\t x:{decoder_tile_size}\t y:{decoder_tile_size}')

        forge_memory.VAE_ALWAYS_TILED = vae_enabled
        forge_memory.VAE_ENCODE_TILE_SIZE_X = forge_memory.VAE_ENCODE_TILE_SIZE_Y = encoder_tile_size
        forge_memory.VAE_DECODE_TILE_SIZE_X = forge_memory.VAE_DECODE_TILE_SIZE_Y = decoder_tile_size
        if _unet_neveroom_active != unet_enabled:
            model_management.unload_all_models()
            if unet_enabled:
                _original_vram_state = model_management.vram_state
                model_management.vram_state = model_management.VRAMState.NO_VRAM
            else:
                if _original_vram_state is not None:
                    model_management.vram_state = _original_vram_state
                _original_vram_state = None
            print(f'VRAM State Changed To {model_management.vram_state.name}')
            _unet_neveroom_active = unet_enabled

        return
    