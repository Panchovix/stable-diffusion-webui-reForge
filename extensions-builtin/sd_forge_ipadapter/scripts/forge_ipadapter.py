from collections.abc import Mapping
from pathlib import Path
import sys

import torch

from modules_forge.supported_preprocessor import PreprocessorClipVision, Preprocessor, PreprocessorParameter
from modules_forge.shared import add_supported_preprocessor
from modules_forge.forge_util import numpy_to_pytorch
from modules_forge.shared import add_supported_control_model
from modules_forge.supported_controlnet import ControlModelPatcher
from lib_ipadapter.IPAdapterPlus import IPAdapterApply, InsightFaceLoader

_CLIP_VISION_H_UC = None
_CLIP_VISION_G_UC = None


def _get_clip_vision_h_uc(ref_tensor):
    global _CLIP_VISION_H_UC
    if _CLIP_VISION_H_UC is None:
        uc_path = Path(__file__).resolve().parents[2] / "forge_legacy_preprocessors" / "annotator" / "clipvision" / "clip_vision_h_uc.data"
        if uc_path.is_file():
            data = torch.load(uc_path, map_location="cpu", weights_only=False)
            _CLIP_VISION_H_UC = data["uc"] if isinstance(data, dict) else data
        else:
            _CLIP_VISION_H_UC = False
    uc = _CLIP_VISION_H_UC
    if isinstance(uc, torch.Tensor) and uc.shape[1:] == ref_tensor.shape[1:]:
        return uc.to(dtype=ref_tensor.dtype).expand(ref_tensor.shape[0], -1, -1).contiguous()
    return torch.zeros_like(ref_tensor)


def _get_clip_vision_g_uc(ref_tensor):
    global _CLIP_VISION_G_UC
    if _CLIP_VISION_G_UC is None:
        legacy_prep = sys.modules.get("legacy_preprocessors.preprocessor")
        if legacy_prep is None:
            try:
                from legacy_preprocessors import preprocessor as legacy_prep
            except ImportError:
                legacy_prep = None
        enc = getattr(legacy_prep, "clip_encoder", {}).get("clip_g") if legacy_prep is not None else None
        if enc is not None:
            import numpy as np
            uc_out = enc(np.zeros((224, 224, 3), dtype=np.uint8))
            _CLIP_VISION_G_UC = uc_out["hidden_states"][-2].detach().cpu()
    uc = _CLIP_VISION_G_UC
    if isinstance(uc, torch.Tensor) and uc.shape[1:] == ref_tensor.shape[1:]:
        return uc.to(dtype=ref_tensor.dtype).expand(ref_tensor.shape[0], -1, -1).contiguous()
    return torch.zeros_like(ref_tensor)


opIPAdapterApply = IPAdapterApply().apply_ipadapter
opInsightFaceLoader = InsightFaceLoader().load_insight_face


class PreprocessorClipVisionForIPAdapter(PreprocessorClipVision):
    def __init__(self, name, url, filename):
        super().__init__(name, url, filename)
        self.tags = ['IP-Adapter']
        self.model_filename_filters = ['IP-Adapter', 'IP_Adapter']
        self.sorting_priority = 20

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        cond = dict(
            clip_vision=self.load_clipvision(),
            image=numpy_to_pytorch(input_image),
            weight_type="original",
            noise=0.0,
            embeds=None,
            unfold_batch=False,
        )
        return cond


class PreprocessorClipVisionWithInsightFaceForIPAdapter(PreprocessorClipVisionForIPAdapter):
    def __init__(self, name, url, filename):
        super().__init__(name, url, filename)
        self.cached_insightface = None

    def load_insightface(self):
        if self.cached_insightface is None:
            self.cached_insightface = opInsightFaceLoader()[0]
        return self.cached_insightface

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        cond = dict(
            clip_vision=self.load_clipvision(),
            insightface=self.load_insightface(),
            image=numpy_to_pytorch(input_image),
            weight_type="original",
            noise=0.0,
            embeds=None,
            unfold_batch=False,
        )
        return cond


class PreprocessorInsightFaceForInstantID(Preprocessor):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.tags = ['Instant-ID']
        self.model_filename_filters = ['Instant-ID', 'Instant_ID']
        self.sorting_priority = 20
        self.slider_resolution = PreprocessorParameter(visible=False)
        self.corp_image_with_a1111_mask_when_in_img2img_inpaint_tab = False
        self.show_control_mode = False
        self.sorting_priority = 10
        self.cached_insightface = None

    def load_insightface(self):
        if self.cached_insightface is None:
            self.cached_insightface = opInsightFaceLoader(name='antelopev2')[0]
        return self.cached_insightface

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        cond = dict(
            clip_vision=None,
            insightface=self.load_insightface(),
            image=numpy_to_pytorch(input_image),
            weight_type="original",
            noise=0.0,
            embeds=None,
            unfold_batch=False,
            instant_id=True
        )
        return cond


add_supported_preprocessor(PreprocessorClipVisionForIPAdapter(
    name='CLIP-ViT-H (IPAdapter)',
    url='https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors',
    filename='CLIP-ViT-H-14.safetensors'
))

add_supported_preprocessor(PreprocessorClipVisionForIPAdapter(
    name='CLIP-ViT-bigG (IPAdapter)',
    url='https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/image_encoder/model.safetensors',
    filename='CLIP-ViT-bigG.safetensors'
))

add_supported_preprocessor(PreprocessorClipVisionWithInsightFaceForIPAdapter(
    name='InsightFace+CLIP-H (IPAdapter)',
    url='https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors',
    filename='CLIP-ViT-H-14.safetensors'
))

add_supported_preprocessor(PreprocessorInsightFaceForInstantID(
    name='InsightFace (InstantID)',
))


class IPAdapterPatcher(ControlModelPatcher):
    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        model = state_dict

        if ckpt_path.lower().endswith(".safetensors"):
            st_model = {"image_proj": {}, "ip_adapter": {}}
            for key in model.keys():
                if key.startswith("image_proj."):
                    st_model["image_proj"][key.replace("image_proj.", "")] = model[key]
                elif key.startswith("ip_adapter."):
                    st_model["ip_adapter"][key.replace("ip_adapter.", "")] = model[key]
            model = st_model

        if "ip_adapter" not in model.keys() or len(model["ip_adapter"]) == 0:
            return None

        model_filename = Path(ckpt_path).name.lower()
        o = IPAdapterPatcher(model, model_filename)
        if 'v2' in model_filename:
            o.faceid_v2 = True
            o.weight_v2 = True

        return o

    def __init__(self, state_dict, model_filename):
        super().__init__()
        self.ip_adapter = state_dict
        self.model_filename = model_filename
        self.faceid_v2 = False
        self.weight_v2 = False
        self.target_blocks = None
        self.unet_model_class = None
        return

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        unet_inner = getattr(getattr(getattr(getattr(process, 'sd_model', None), 'forge_objects', None), 'unet', None), 'model', None)
        self.unet_model_class = type(unet_inner) if unet_inner is not None else None

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        unet = process.sd_model.forge_objects.unet
        unet_inner = getattr(unet, "model", None)
        current_unet_class = type(unet_inner) if unet_inner is not None else None
        if self.unet_model_class is not None and current_unet_class is not None and current_unet_class is not self.unet_model_class:
            target = getattr(getattr(process.sd_model, "sd_checkpoint_info", None), "short_title", current_unet_class.__name__)
            from modules_forge import native_pipeline
            native_pipeline.notice(process, f"IP-Adapter {self.model_filename}: loaded for {self.unet_model_class.__name__}, skipped on {target}")
            return
        if hasattr(cond, "face_embed") and hasattr(cond, "clip_embed"):
            f_emb = cond.face_embed.unsqueeze(0) if cond.face_embed.ndim == 1 else cond.face_embed
            c_hidden = cond.clip_embed["hidden_states"][-2]
            c_zeroed = _get_clip_vision_h_uc(c_hidden)
            cond = {
                "embeds": torch.stack([c_hidden.cpu(), c_zeroed.cpu()], dim=0),
                "face_embeds": (f_emb.cpu(), torch.zeros_like(f_emb).cpu()),
                "noise": 0.0,
                "unfold_batch": False,
            }
        elif isinstance(cond, torch.Tensor):
            f_emb = cond.unsqueeze(0) if cond.ndim == 1 else cond
            cond = {
                "embeds": torch.stack([f_emb.cpu(), torch.zeros_like(f_emb).cpu()], dim=0),
                "face_embeds": (f_emb.cpu(), torch.zeros_like(f_emb).cpu()),
                "noise": 0.0,
                "unfold_batch": False,
            }
        elif isinstance(cond, Mapping) and "clip_vision" not in cond and ("image_embeds" in cond or "hidden_states" in cond):
            img_proj = self.ip_adapter.get("image_proj", {})
            is_plus = (
                "proj.3.weight" in img_proj
                or "latents" in img_proj
                or "perceiver_resampler.proj_in.weight" in img_proj
            )
            if is_plus:
                c_emb = cond["hidden_states"][-2]
                if c_emb.shape[-1] == 1280:
                    c_zeroed = _get_clip_vision_h_uc(c_emb)
                elif c_emb.shape[-1] == 1664:
                    c_zeroed = _get_clip_vision_g_uc(c_emb)
                else:
                    c_zeroed = torch.zeros_like(c_emb)
            else:
                c_emb = cond["image_embeds"]
                c_zeroed = torch.zeros_like(c_emb)
            cond = {
                "embeds": torch.stack([c_emb.cpu(), c_zeroed.cpu()], dim=0),
                "noise": 0.0,
                "unfold_batch": False,
            }
        else:
            cond = dict(cond)

        if isinstance(self.positive_advanced_weighting, (list, tuple)):
            weight = list(self.positive_advanced_weighting)
            cond["weight_type"] = "advanced"
        else:
            weight = self.strength
            cond["weight_type"] = "original"

        unet = opIPAdapterApply(
            ipadapter=self.ip_adapter,
            model_filename=self.model_filename,
            model=unet,
            weight=weight,
            start_at=self.start_percent,
            end_at=self.end_percent,
            faceid_v2=self.faceid_v2,
            weight_v2=self.weight_v2,
            attn_mask=mask.squeeze(1) if mask is not None else None,
            target_blocks=self.target_blocks,
            **cond,
        )[0]

        process.sd_model.forge_objects.unet = unet
        return


add_supported_control_model(IPAdapterPatcher)
