from modules_forge._comfy import model_management

VAE_ALWAYS_TILED = False
VAE_ENCODE_TILE_SIZE_X = 512
VAE_ENCODE_TILE_SIZE_Y = 512
VAE_DECODE_TILE_SIZE_X = 64
VAE_DECODE_TILE_SIZE_Y = 64


def enable_ipadapter_layer_cache():
    return model_management.vram_state == model_management.VRAMState.HIGH_VRAM
