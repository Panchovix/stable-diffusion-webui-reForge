import os
import re
from functools import lru_cache

import spandrel

from modules import modelloader, devices, errors, shared
from modules.shared import opts
from modules.upscaler import Upscaler, UpscalerData
from modules.upscaler_utils import upscale_with_offload
from modules_forge.forge_util import prepare_free_memory


class UpscalerSpandrel(Upscaler):
    def __init__(self, dirname):
        self.name = "Spandrel"
        self.scalers = []
        self.user_path = dirname
        self.model_path = os.path.join(shared.models_path, "upscale_models")
        super().__init__()

        for file in self.find_models(ext_filter=[".pt", ".pth", ".safetensors"]):
            name = modelloader.friendly_name(file)

            if match := re.search(r"(\d)[xX]|[xX](\d)", name):
                scale = int(match.group(1) or match.group(2))
            else:
                scale = 4

            scaler_data = UpscalerData(name, file, upscaler=self, scale=scale)
            self.scalers.append(scaler_data)

    def do_upscale(self, img, selected_model):
        prepare_free_memory()
        try:
            model = self.load_model(selected_model)
        except Exception:
            errors.report(f"Unable to load upscale model {selected_model}", exc_info=True)
            return img
        return upscale_with_offload(
            model=model,
            img=img,
            device=devices.device_esrgan,
            tile_size=opts.SPANDREL_tile,
            tile_overlap=opts.SPANDREL_tile_overlap,
        )

    def load_model(self, path: str):
        return self._load_model_cached(path, bool(opts.prefer_fp16_upscalers))

    @lru_cache(maxsize=2)
    def _load_model_cached(self, path: str, prefer_half: bool):
        model = modelloader.load_spandrel_model(path, device=devices.cpu, prefer_half=prefer_half)
        if not isinstance(model, spandrel.ImageModelDescriptor):
            raise ValueError(f"{os.path.basename(path)} is a {model.architecture.name} model, which is not an upscaler ({type(model).__name__})")
        return model
