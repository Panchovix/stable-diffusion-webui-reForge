import contextlib
import importlib.metadata
import logging
import re

import numpy
import torch
from PIL import Image

from modules.upscaler import Upscaler, UpscalerData

logger = logging.getLogger(__name__)
# modes that keep the input size, as in the RTX Video Super Resolution node of Comfy-Org
SAME_SIZE = ('DENOISE_', 'DEBLUR_')
# 0.1.0.1 gives black output on Linux
MINIMUM_VERSION = '0.2.0.0'
warned_version = False


def package_version():
    try:
        return importlib.metadata.version('nvidia-vfx')
    except importlib.metadata.PackageNotFoundError:
        return None


def dotted(version):
    match = re.match(r'\d+(\.\d+)*', version)
    return tuple(int(part) for part in match.group(0).split('.')) if match else ()


def recent_enough(version):
    try:
        from packaging.version import Version, InvalidVersion
    except ImportError:
        return dotted(version) >= dotted(MINIMUM_VERSION)
    try:
        return Version(version) >= Version(MINIMUM_VERSION)
    except InvalidVersion:
        return dotted(version) >= dotted(MINIMUM_VERSION)


def bindings():
    global warned_version
    version = package_version()
    if version is None:
        logger.debug('RTX Video Super Resolution not available: the nvidia-vfx package is not installed')
        return None
    if not recent_enough(version):
        if not warned_version:
            warned_version = True
            logger.warning('RTX Video Super Resolution disabled: nvidia-vfx %s is installed and %s or later is needed', version, MINIMUM_VERSION)
        return None
    try:
        import nvvfx
    except Exception as e:
        logger.debug('RTX Video Super Resolution not available: %s', e)
        return None
    import comfy.model_management
    if comfy.model_management.get_torch_device().type != 'cuda':
        logger.debug('RTX Video Super Resolution not available: the backend device is not CUDA')
        return None
    return nvvfx


class UpscalerRTXVSR(Upscaler):
    def __init__(self, dirname=None):
        super().__init__(False)
        self.name = 'RTX VSR'
        self.effect = None
        self.active = False
        self.scalers = []
        nvvfx = bindings()
        if nvvfx is None:
            return
        for mode in nvvfx.QualityLevel.__members__:
            self.scalers.append(UpscalerData(f'RTX VSR {mode}', mode, self, 1 if mode.startswith(SAME_SIZE) else 2))

    def load_model(self, path):
        return None

    @contextlib.contextmanager
    def session(self):
        # the effect lives for one image, one batch, or one video and is closed after it
        if self.active:
            yield
            return
        from modules import upscaler_utils

        if upscaler_utils.is_upscaler_session_active():
            self.active = True

            def _release_session():
                self.active = False
                self.release()

            upscaler_utils.register_session_cleanup(id(self), _release_session)
            yield
            return
        self.active = True
        try:
            yield
        finally:
            self.active = False
            self.release()

    def release(self):
        if self.effect is not None:
            key, stack, effect = self.effect
            self.effect = None
            with torch.cuda.device(torch.device('cuda', key[1])):
                stack.close()

    def cached_effect(self, nvvfx, mode, index, size, out):
        key = (mode, index, size, out)
        if self.effect is not None and self.effect[0] == key:
            return self.effect[2]
        self.release()
        with torch.cuda.device(torch.device('cuda', index)), contextlib.ExitStack() as stack:
            effect = stack.enter_context(nvvfx.VideoSuperRes(quality=nvvfx.QualityLevel[mode], strength=1.0, device=index, image_encoding=nvvfx.ImageEncoding.RGB8))
            effect.output_width, effect.output_height = out
            effect.load()
            self.effect = (key, stack.pop_all(), effect)
        return effect

    def upscale(self, img, scale, selected_model=None):
        with self.session():
            return super().upscale(img, scale, selected_model)

    def do_upscale(self, img, selected_model):
        import nvvfx
        import comfy.model_management

        device = comfy.model_management.get_torch_device()
        if device.type != 'cuda':
            raise RuntimeError('RTX Video Super Resolution needs a CUDA device')
        index = device.index if device.index is not None else torch.cuda.current_device()
        size = img.size
        if selected_model.startswith(SAME_SIZE):
            out = size
        else:
            out = tuple(max(8, round(int(side * self.scale) / 8) * 8) for side in size)
        with self.session():
            effect = self.cached_effect(nvvfx, selected_model, index, size, out)
            rgb = img if img.mode == 'RGB' else img.convert('RGB')
            frame_u8 = torch.from_numpy(numpy.asarray(rgb, dtype=numpy.uint8))
            with torch.cuda.device(device), torch.inference_mode():
                frame = frame_u8.to(device=device, dtype=torch.float32).mul_(1.0 / 255.0).movedim(-1, 0).contiguous()
                output = torch.from_dlpack(effect.run(frame).image).clone().movedim(0, -1)
                output.mul_(255.0).round_().clamp_(0.0, 255.0)
                return Image.fromarray(output.to(torch.uint8).cpu().numpy())
