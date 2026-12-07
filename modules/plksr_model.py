import os
import re
from functools import lru_cache
from modules import modelloader, devices, errors
from modules.shared import opts, cmd_opts, models_path
from modules.upscaler import Upscaler, UpscalerData
from modules.upscaler_utils import upscale_with_offload
from modules_forge.forge_util import prepare_free_memory


class UpscalerPLKSR(Upscaler):
    def __init__(self, dirname=None):
        self.name = "PLKSR"
        self.model_path = os.path.join(models_path, "PLKSR")
        self.model_name = "PLKSR"
        self.model_url = None
        self.scalers = []
        self.user_path = dirname
        super().__init__(create_dirs=True)

        for file in self.find_models(ext_filter=[".pt", ".pth", ".safetensors"]):
            if file.startswith("http"):
                name = self.model_name
            else:
                name = modelloader.friendly_name(file)

            if match := re.search(r"(\d)[xX]|[xX](\d)", name):
                scale = int(match.group(1) or match.group(2))
            else:
                scale = 4

            scaler_data = UpscalerData(name, file, self, scale)
            self.scalers.append(scaler_data)

    def do_upscale(self, img, selected_model):
        prepare_free_memory()
        try:
            model = self.load_model(selected_model)
        except Exception:
            errors.report(f"Unable to load PLKSR model {selected_model}", exc_info=True)
            return img
        return upscale_with_offload(
            model=model,
            img=img,
            device=devices.device_esrgan,
            tile_size=opts.PLKSR_tile,
            tile_overlap=opts.PLKSR_tile_overlap,
        )

    def load_model(self, path: str):
        return self._load_model_cached(path, bool(opts.prefer_fp16_upscalers))

    @lru_cache(maxsize=2)
    def _load_model_cached(self, path: str, prefer_half: bool):
        if not path.startswith("http"):
            filename = path
        else:
            filename = modelloader.load_file_from_url(
                url=path,
                model_dir=self.model_download_path,
                file_name=path.rsplit("/", 1)[-1],
            )

        return modelloader.load_spandrel_model(filename, device=devices.cpu, prefer_half=prefer_half)
    