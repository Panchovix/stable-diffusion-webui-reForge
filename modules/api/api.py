import base64
import enum
import io
import math
import os
from pathlib import Path
import time
import datetime
import uvicorn
import ipaddress
import requests
import gradio as gr
import numpy as np
from threading import Lock
from io import BytesIO
from fastapi import APIRouter, Body, Depends, FastAPI, Request, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import HTTPException
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from secrets import compare_digest

import modules.shared as shared
from modules import model_dirs, sd_samplers, deepbooru, sd_hijack, images, scripts, ui, postprocessing, processing, errors, restart, shared_items, script_callbacks, infotext_utils, sd_models, sd_schedulers
from modules.api import models
from modules.seed_utils import parse_seed
from modules.shared import opts
from modules.processing import StableDiffusionProcessingTxt2Img, StableDiffusionProcessingImg2Img, process_images
from PIL import Image, PngImagePlugin
from modules.sd_models_config import find_checkpoint_config_near_filename
from modules.realesrgan_model import get_realesrgan_models
from typing import Annotated, Any, Union, get_args, get_origin
import types
import piexif
import piexif.helper
from contextlib import closing
from modules.progress import create_task_id, add_task_to_queue, start_task, finish_task, current_task, pending_tasks
from modules_forge import family_controls, main_thread, media, sdnq_quant

CHECKPOINT_LOAD_OPTIONS = frozenset((
    *processing.role_options,
    "sd_vae_overrides_per_model_preferences",
    "sd_unet_dtype",
    "sd_text_encoder_dtype",
    "sd_vae_dtype",
    "attention_kernel",
    "torch_compile",
    *sdnq_quant.SETTINGS_KEYS,
    "sdnq_attn_dtype",
    "sdnq_attn_smooth_k",
    "sdnq_attn_hadamard",
))

ALWAYSON_SCRIPT_ALIASES = {
    "mahiro cfg for reforge": ("CFG & Guidance", 0, 1),
    "rescalecfg for reforge": ("CFG & Guidance", 1, 3),
    '"apg\'s now your cfg" and guidance limiter for reforge': ("CFG & Guidance", 4, 8),
    "dynamicthresholding (cfg-fix) integrated": ("CFG & Guidance", 12, 13),
    "dit guidance (slg & nag)": ("CFG & Guidance", 25, 14),
    "advanced model sampling for reforge": ("CFG & Guidance", 39, 17),
    "freeu integrated": ("Classic UNet Tweaks", 0, 7),
    "selfattentionguidance integrated": ("Classic UNet Tweaks", 7, 3),
    "hypertile integrated": ("Classic UNet Tweaks", 10, 5),
    "kohya hrfix integrated": ("Classic UNet Tweaks", 15, 8),
    "latentmodifier integrated": ("Classic UNet Tweaks", 23, 25),
}


def field_type(model, name):
    """The type a field of an API model holds, without Optional, constraints or the list or dict around it, as pydantic 1 gave it."""
    annotation = model.model_fields[name].annotation
    while True:
        origin, args = get_origin(annotation), get_args(annotation)
        if origin is Annotated:
            annotation = args[0]
        elif origin in (Union, types.UnionType):
            rest = [x for x in args if x is not type(None)]
            if len(rest) != 1:
                return annotation
            annotation = rest[0]
        elif origin in (list, set, frozenset) and args:
            annotation = args[0]
        elif origin is dict and len(args) == 2:
            annotation = args[1]
        else:
            return annotation


def script_name_to_index(name, scripts):
    try:
        return [script.title().lower() for script in scripts].index(name.lower())
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Script '{name}' not found") from e


def validate_sampler_name(name):
    config = sd_samplers.all_samplers_map.get(name, None)
    if config is None:
        raise HTTPException(status_code=400, detail="Sampler not found")

    return name


def setUpscalers(req: dict):
    reqDict = vars(req)
    reqDict['extras_upscaler_1'] = reqDict.pop('upscaler_1', None)
    reqDict['extras_upscaler_2'] = reqDict.pop('upscaler_2', None)
    return reqDict


def verify_url(url):
    """Returns True if the url refers to a global HTTP(S) resource (IPv4 and IPv6)."""

    import socket
    from urllib.parse import urlparse
    try:
        parsed_url = urlparse(url)
        if parsed_url.scheme not in ("http", "https"):
            return False
        hostname = parsed_url.hostname
        if not hostname:
            return False
        infos = socket.getaddrinfo(hostname, parsed_url.port or (443 if parsed_url.scheme == "https" else 80), type=socket.SOCK_STREAM)
        if not infos:
            return False
        for info in infos:
            ip_str = info[4][0]
            ip_addr = ipaddress.ip_address(ip_str)
            if isinstance(ip_addr, ipaddress.IPv6Address) and ip_addr.ipv4_mapped is not None:
                ip_addr = ip_addr.ipv4_mapped
            if not ip_addr.is_global:
                return False
    except Exception:
        return False

    return True


def _fetch_remote_image_bytes(url):
    from urllib.parse import urljoin

    if not opts.api_enable_requests:
        raise HTTPException(status_code=500, detail="Requests not allowed")

    headers = {'user-agent': opts.api_useragent} if opts.api_useragent else {}
    current_url = url
    for _ in range(5):
        if opts.api_forbid_local_requests and not verify_url(current_url):
            raise HTTPException(status_code=500, detail="Request to local resource not allowed")
        response = requests.get(current_url, timeout=30, headers=headers, allow_redirects=False)
        if response.is_redirect or response.is_permanent_redirect or response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("location")
            if not location:
                break
            current_url = urljoin(current_url, location)
            continue
        return response.content
    raise HTTPException(status_code=500, detail="Too many redirects while fetching image url")


def decode_base64_to_image(encoding):
    if encoding.startswith("http://") or encoding.startswith("https://"):
        raw_bytes = _fetch_remote_image_bytes(encoding)
        try:
            image = images.read(BytesIO(raw_bytes))
            return image
        except Exception as e:
            raise HTTPException(status_code=500, detail="Invalid image url") from e

    if encoding.startswith("data:image/"):
        encoding = encoding.split(",", 1)[1]
    try:
        image = images.read(BytesIO(base64.b64decode(encoding)))
        return image
    except Exception as e:
        raise HTTPException(status_code=500, detail="Invalid encoded image") from e


def _flow_match_options(values):
    from modules_forge import flow_match

    try:
        return flow_match.exclusive(values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _validate_stage_options(values):
    if "moss_do_reference" in values and values["moss_do_reference"] not in family_controls.MOSS_REFERENCE_METHODS:
        choices = ", ".join(family_controls.MOSS_REFERENCE_METHODS)
        raise HTTPException(status_code=422, detail=f"moss_do_reference must be one of {choices}")
    if "control_net_model_cache_size" in values:
        size = values["control_net_model_cache_size"]
        if type(size) not in (int, float) or not 0 <= size <= 10 or int(size) != size:
            raise HTTPException(status_code=422, detail="control_net_model_cache_size must be an integer between 0 and 10")
    if "video_container" in values and values["video_container"] not in media.VIDEO_CONTAINERS:
        raise HTTPException(status_code=422, detail="video_container must be mp4 or mkv")
    for key, maximum in (("token_merging_stride", 8), ("token_merging_downsample", 4)):
        if key in values:
            value = values[key]
            if type(value) not in (int, float) or not 1 <= value <= maximum or int(value) != value:
                raise HTTPException(status_code=422, detail=f"{key} must be an integer between 1 and {maximum}")
    for key in ("token_merging_no_rand", "txt2img_upscale_single_batch", "klein_do_reference", "anima_do_reference",
                "qwen21_do_reference", "krea2_do_reference"):
        if key in values and not isinstance(values[key], bool):
            raise HTTPException(status_code=422, detail=f"{key} must be a boolean")
    if "refiner_lora_replacement" in values:
        from modules_forge.refiner_loras import parse_rules
        if not isinstance(values["refiner_lora_replacement"], str):
            raise HTTPException(status_code=422, detail="Refiner LoRA rules must be text")
        try:
            parse_rules(values["refiner_lora_replacement"])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid Refiner LoRA rules. {exc}") from exc


def _validate_input_references(req):
    """Check slot limits before decoding images or loading the requested checkpoint."""
    count = len(getattr(req, "reference_images", None) or ())
    recipes = getattr(req, "recipes", None) or {}
    if count < 3 and "edit" not in recipes and "qwen21_edit" not in recipes:
        return

    settings = getattr(req, "override_settings", None) or {}
    _, family, _ = family_controls.effective(settings)
    cls = getattr(family, "cls", None)
    limits = {
        "QwenImage21": ("qwen21_edit", "qwen21_do_reference", 16),
        "Krea2": ("qwen_edit_plus", "krea2_do_reference", 3),
    }
    if cls in limits:
        recipe, option, maximum = limits[cls]
        config = recipes.get(recipe, True)
        if config is False or config is None:
            return
        if getattr(req, "init_images", None) and settings.get(option, getattr(shared.opts, option, False)):
            count += 1
        if count > maximum:
            raise HTTPException(status_code=422, detail=f"{cls} accepts at most {maximum} reference images including the img2img input")
        if recipe == "qwen21_edit" and "qwen21_edit" in recipes and config is not True:
            resolution = config.get("resolution", 1024) if isinstance(config, dict) else config
            if type(resolution) is not int or not 0 <= resolution <= 4096 or resolution % 32:
                raise HTTPException(status_code=422, detail="qwen21_edit resolution must be 0 or a multiple of 32 up to 4096")
    elif cls == "MOSSImage" and "edit" in recipes:
        config = recipes["edit"]
        if config is None or isinstance(config, bool):
            return
        args = config if isinstance(config, dict) else {"edit_format": config}
        if "edit_format" in args and args["edit_format"] not in family_controls.MOSS_REFERENCE_METHODS[1:]:
            raise HTTPException(status_code=422, detail="Invalid MOSS edit_format")
        strength = args.get("image_strength", 1.0)
        if type(strength) not in (int, float) or not 0 <= strength < float("inf"):
            raise HTTPException(status_code=422, detail="MOSS image_strength must be a finite non-negative number")


def _validate_sampling_request(req):
    from modules_forge.flow_match import FLAGS, validate_schedules

    if getattr(req, "override_settings", None):
        req.override_settings = _flow_match_options(req.override_settings)
        _validate_stage_options(req.override_settings)
        if "control_net_model_cache_size" in req.override_settings:
            raise HTTPException(status_code=422, detail="control_net_model_cache_size is a startup setting. Set it in /sdapi/v1/options and restart the server.")
    _validate_input_references(req)
    for prefix in ("", "hr_"):
        _flow_match_options({key: getattr(req, prefix + key) for key in FLAGS if getattr(req, prefix + key, None) is not None})
    try:
        validate_schedules(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    rules = getattr(req, "refiner_lora_replacement", None)
    if rules is not None:
        _validate_stage_options({"refiner_lora_replacement": rules})


def validate_family_request(req):
    message = family_controls.request_error(req)
    if message is not None:
        raise HTTPException(status_code=422, detail=message)


def decode_family_image(encoding):
    if encoding.startswith("http://") or encoding.startswith("https://"):
        raw_bytes = _fetch_remote_image_bytes(encoding)
        try:
            images.read(BytesIO(raw_bytes))
        except Exception as e:
            raise HTTPException(status_code=500, detail="Invalid image url") from e
        return raw_bytes
    decode_base64_to_image(encoding)
    # the file itself, which the native pipeline reads like LoadImage of the pin
    return base64.b64decode(encoding.split(",", 1)[1] if encoding.startswith("data:image/") else encoding)


def decode_family_images(args):
    decoded = {}
    for name in ('first_frame', 'last_frame', 'reference_images'):
        value = args.pop(name, None)
        if value is None:
            continue
        try:
            decoded[name] = [decode_family_image(x) for x in value] if isinstance(value, list) else decode_family_image(value)
        except HTTPException as e:
            raise HTTPException(status_code=422, detail=f"{name}: {e.detail}") from e
    for name in ('reference_videos', 'reference_video_audios', 'reference_audios', 'control_video', 'pose_video', 'face_video', 'background_video', 'character_mask'):
        value = args.pop(name, None)
        if value is None:
            continue
        try:
            files = [None if x is None else base64.b64decode(x.split(",", 1)[1] if x.startswith("data:") else x) for x in (value if isinstance(value, list) else [value])]
        except ValueError as e:
            raise HTTPException(status_code=422, detail=f"{name}: invalid base64 file") from e
        decoded[name] = files if isinstance(value, list) else files[0]
    return decoded


def api_extra_images(processed):
    """Images that scripts add through p.extra_result_images, which the UI already returns."""
    images = []
    for image in getattr(processed, "extra_images", None) or []:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        images.append(image)
    return images


def api_media(processed):
    out = {'videos': [], 'audios': []}
    for result in getattr(processed, 'media', None) or []:
        if result.path is None:
            raw = media.encode(result)
        else:
            with open(result.path, 'rb') as file:
                raw = file.read()
        data = base64.b64encode(raw).decode()
        video = result.kind != 'audio'
        out['videos' if video else 'audios'].append(models.MediaItem(
            data=data, mime=media.mime(result), fps=float(result.fps) if video else None, frames=len(result.frames) if video else None,
            sample_rate=None if result.audio is None else int(result.sample_rate)))
    return out


def encode_pil_to_base64(image):
    with io.BytesIO() as output_bytes:
        if isinstance(image, str):
            return image
        if opts.samples_format.lower() == 'png':
            use_metadata = False
            metadata = PngImagePlugin.PngInfo()
            for key, value in image.info.items():
                if isinstance(key, str) and isinstance(value, str):
                    metadata.add_text(key, value)
                    use_metadata = True
            stealth_opt = getattr(opts, "stealth_pnginfo_opt", "None")
            stealth_mode = stealth_opt if (opts.enable_pnginfo and stealth_opt and stealth_opt != "None") else None
            images.save_png(image, output_bytes, pnginfo=(metadata if use_metadata else None), quality=opts.jpeg_quality, compress_level=4, stealth_mode=stealth_mode)

        elif opts.samples_format.lower() in ("jpg", "jpeg", "webp"):
            if image.mode in ("RGBA", "P"):
                image = image.convert("RGB")
            parameters = image.info.get('parameters', None)
            exif_bytes = piexif.dump({
                "Exif": { piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(parameters or "", encoding="unicode") }
            })
            if opts.samples_format.lower() in ("jpg", "jpeg"):
                image.save(output_bytes, format="JPEG", exif = exif_bytes, quality=opts.jpeg_quality)
            else:
                image.save(output_bytes, format="WEBP", exif = exif_bytes, quality=opts.jpeg_quality, lossless=opts.webp_lossless)

        else:
            raise HTTPException(status_code=500, detail="Invalid image format")

        bytes_data = output_bytes.getvalue()

    return base64.b64encode(bytes_data)


def api_middleware(app: FastAPI):
    rich_available = False
    try:
        if os.environ.get('WEBUI_RICH_EXCEPTIONS', None) is not None:
            import anyio  # importing just so it can be placed on silent list
            import starlette  # importing just so it can be placed on silent list
            from rich.console import Console
            console = Console()
            rich_available = True
    except Exception:
        pass

    app.middleware_stack = None  # the server may already be serving requests
    @app.middleware("http")
    async def log_and_time(req: Request, call_next):
        ts = time.time()
        res: Response = await call_next(req)
        duration = str(round(time.time() - ts, 4))
        res.headers["X-Process-Time"] = duration
        endpoint = req.scope.get('path', 'err')
        if shared.cmd_opts.api_log and endpoint.startswith('/sdapi'):
            print('API {t} {code} {prot}/{ver} {method} {endpoint} {cli} {duration}'.format(
                t=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                code=res.status_code,
                ver=req.scope.get('http_version', '0.0'),
                cli=req.scope.get('client', ('0:0.0.0', 0))[0],
                prot=req.scope.get('scheme', 'err'),
                method=req.scope.get('method', 'err'),
                endpoint=endpoint,
                duration=duration,
            ))
        return res

    def handle_exception(request: Request, e: Exception):
        err = {
            "error": type(e).__name__,
            "detail": vars(e).get('detail', ''),
            "body": vars(e).get('body', ''),
            # Starlette 0.50 added __str__ to HTTPException: keep the previous empty errors field
            "errors": "" if isinstance(e, StarletteHTTPException) else str(e),
        }
        if not isinstance(e, HTTPException):  # do not print backtrace on known httpexceptions
            message = f"API error: {request.method}: {request.url} {err}"
            if rich_available:
                print(message)
                console.print_exception(show_locals=True, max_frames=2, extra_lines=1, suppress=[anyio, starlette], word_wrap=False, width=min([console.width, 200]))
            else:
                errors.report(message, exc_info=True)
        return JSONResponse(
            status_code=vars(e).get('status_code', 500),
            content=jsonable_encoder(err),
            headers=e.headers if isinstance(e, StarletteHTTPException) else None,
        )

    app.middleware_stack = None
    @app.middleware("http")
    async def exception_handling(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as e:
            return handle_exception(request, e)

    @app.exception_handler(Exception)
    async def fastapi_exception_handler(request: Request, e: Exception):
        return handle_exception(request, e)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, e: HTTPException):
        return handle_exception(request, e)
    app.middleware_stack = None


class Api:
    def __init__(self, app: FastAPI, queue_lock: Lock):
        if shared.cmd_opts.api_auth:
            self.credentials = {}
            for auth in shared.cmd_opts.api_auth.split(","):
                user, password = auth.split(":", 1)
                self.credentials[user] = password

        self.router = APIRouter()
        self.app = app
        # Registered before on_app_started. Absence means the API is disabled.
        app.state.reforge_api_dependencies = self._route_dependencies()
        self.queue_lock = queue_lock
        self.default_script_arg_txt2img = []
        self.default_script_arg_img2img = []

        txt2img_script_runner = scripts.scripts_txt2img
        img2img_script_runner = scripts.scripts_img2img

        if not txt2img_script_runner.scripts or not img2img_script_runner.scripts:
            ui.create_ui()

        if not txt2img_script_runner.scripts:
            txt2img_script_runner.initialize_scripts(False)
        if not self.default_script_arg_txt2img:
            self.default_script_arg_txt2img = self.init_default_script_args(txt2img_script_runner)

        if not img2img_script_runner.scripts:
            img2img_script_runner.initialize_scripts(True)
        if not self.default_script_arg_img2img:
            self.default_script_arg_img2img = self.init_default_script_args(img2img_script_runner)

        api_middleware(self.app)
        self.add_api_route("/sdapi/v1/txt2img", self.text2imgapi, methods=["POST"], response_model=models.TextToImageResponse)
        self.add_api_route("/sdapi/v1/img2img", self.img2imgapi, methods=["POST"], response_model=models.ImageToImageResponse)
        self.add_api_route("/sdapi/v1/extra-single-image", self.extras_single_image_api, methods=["POST"], response_model=models.ExtrasSingleImageResponse)
        self.add_api_route("/sdapi/v1/extra-batch-images", self.extras_batch_images_api, methods=["POST"], response_model=models.ExtrasBatchImagesResponse)
        self.add_api_route("/sdapi/v1/vision/models", self.vision_models_api, methods=["GET"])
        self.add_api_route("/sdapi/v1/vision/run", self.vision_run_api, methods=["POST"])
        self.add_api_route("/sdapi/v1/upscale/models", self.upscale_models_api, methods=["GET"])
        self.add_api_route("/sdapi/v1/upscale/run", self.upscale_run_api, methods=["POST"])
        self.add_api_route("/sdapi/v1/3d/models", self.threed_models_api, methods=["GET"])
        self.add_api_route("/sdapi/v1/3d/run", self.threed_run_api, methods=["POST"])
        self.add_api_route("/sdapi/v1/png-info", self.pnginfoapi, methods=["POST"], response_model=models.PNGInfoResponse)
        self.add_api_route("/sdapi/v1/progress", self.progressapi, methods=["GET"], response_model=models.ProgressResponse)
        self.add_api_route("/sdapi/v1/interrogate", self.interrogateapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/interrupt", self.interruptapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/skip", self.skip, methods=["POST"])
        self.options_model = models.options_response_model()
        self.add_api_route("/sdapi/v1/options", self.get_config, methods=["GET"], response_model=self.options_model)
        self.add_api_route("/sdapi/v1/options", self.set_config, methods=["POST"])
        self.add_api_route("/sdapi/v1/cmd-flags", self.get_cmd_flags, methods=["GET"], response_model=models.FlagsModel)
        self.add_api_route("/sdapi/v1/samplers", self.get_samplers, methods=["GET"], response_model=list[models.SamplerItem])
        self.add_api_route("/sdapi/v1/schedulers", self.get_schedulers, methods=["GET"], response_model=list[models.SchedulerItem])
        self.add_api_route("/sdapi/v1/upscalers", self.get_upscalers, methods=["GET"], response_model=list[models.UpscalerItem])
        self.add_api_route("/sdapi/v1/latent-upscale-modes", self.get_latent_upscale_modes, methods=["GET"], response_model=list[models.LatentUpscalerModeItem])
        self.add_api_route("/sdapi/v1/sd-models", self.get_sd_models, methods=["GET"], response_model=list[models.SDModelItem])
        self.add_api_route("/sdapi/v1/sd-vae", self.get_sd_vaes, methods=["GET"], response_model=list[models.SDVaeItem])
        self.add_api_route("/sdapi/v1/face-restorers", self.get_face_restorers, methods=["GET"], response_model=list[models.FaceRestorerItem])
        self.add_api_route("/sdapi/v1/realesrgan-models", self.get_realesrgan_models, methods=["GET"], response_model=list[models.RealesrganItem])
        self.add_api_route("/sdapi/v1/prompt-styles", self.get_prompt_styles, methods=["GET"], response_model=list[models.PromptStyleItem])
        self.add_api_route("/sdapi/v1/embeddings", self.get_embeddings, methods=["GET"], response_model=models.EmbeddingsResponse)
        self.add_api_route("/sdapi/v1/refresh-embeddings", self.refresh_embeddings, methods=["POST"])
        self.add_api_route("/sdapi/v1/refresh-checkpoints", self.refresh_checkpoints, methods=["POST"])
        self.add_api_route("/sdapi/v1/refresh-vae", self.refresh_vae, methods=["POST"])
        self.add_api_route("/sdapi/v1/memory", self.get_memory, methods=["GET"], response_model=models.MemoryResponse)
        self.add_api_route("/sdapi/v1/unload-checkpoint", self.unloadapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/reload-checkpoint", self.reloadapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/scripts", self.get_scripts_list, methods=["GET"], response_model=models.ScriptsList)
        self.add_api_route("/sdapi/v1/script-info", self.get_script_info, methods=["GET"], response_model=list[models.ScriptInfo])
        self.add_api_route("/sdapi/v1/extensions", self.get_extensions_list, methods=["GET"], response_model=list[models.ExtensionItem])

        if shared.cmd_opts.api_server_stop:
            self.add_api_route("/sdapi/v1/server-kill", self.kill_webui, methods=["POST"])
            self.add_api_route("/sdapi/v1/server-restart", self.restart_webui, methods=["POST"])
            self.add_api_route("/sdapi/v1/server-stop", self.stop_webui, methods=["POST"])



    def add_api_route(self, path: str, endpoint, **kwargs):
        deps = self._route_dependencies() + tuple(kwargs.pop("dependencies", None) or ())
        return self.app.add_api_route(path, endpoint, dependencies=deps, **kwargs)

    def _route_dependencies(self):
        return (Depends(self.auth),) if shared.cmd_opts.api_auth else ()

    def auth(self, credentials: HTTPBasicCredentials = Depends(HTTPBasic())):
        if credentials.username in self.credentials:
            if compare_digest(credentials.password, self.credentials[credentials.username]):
                return True

        raise HTTPException(status_code=401, detail="Incorrect username or password", headers={"WWW-Authenticate": "Basic"})

    def get_selectable_script(self, script_name, script_runner):
        if script_name is None or script_name == "":
            return None, None

        script_idx = script_name_to_index(script_name, script_runner.selectable_scripts)
        script = script_runner.selectable_scripts[script_idx]
        return script, script_idx

    def get_scripts_list(self):
        t2ilist = [script.name for script in scripts.scripts_txt2img.scripts if script.name is not None]
        i2ilist = [script.name for script in scripts.scripts_img2img.scripts if script.name is not None]

        return models.ScriptsList(txt2img=t2ilist, img2img=i2ilist)

    def get_script_info(self):
        res = []

        for script_list in [scripts.scripts_txt2img.scripts, scripts.scripts_img2img.scripts]:
            res += [script.api_info for script in script_list if script.api_info is not None]

        return res

    def get_script(self, script_name, script_runner):
        if script_name is None or script_name == "":
            return None, None

        script_idx = script_name_to_index(script_name, script_runner.scripts)
        return script_runner.scripts[script_idx]

    def init_default_script_args(self, script_runner):
        #find max idx from the scripts in runner and generate a none array to init script_args
        last_arg_index = 1
        for script in script_runner.scripts:
            if last_arg_index < script.args_to:
                last_arg_index = script.args_to
        # None everywhere except position 0 to initialize script args
        script_args = [None]*last_arg_index
        script_args[0] = 0

        # get default values
        with gr.Blocks(): # will throw errors calling ui function without this
            for script in script_runner.scripts:
                elems = script.ui(script.is_img2img)
                if elems:
                    ui_default_values = [elem.value for elem in elems]
                    script_args[script.args_from:script.args_to] = ui_default_values
        return script_args

    def init_script_args(self, request, default_script_args, selectable_scripts, selectable_idx, script_runner, *, input_script_args=None):
        script_args = default_script_args.copy()

        if input_script_args is not None:
            for index, value in input_script_args.items():
                script_args[index] = value

        # position 0 in script_arg is the idx+1 of the selectable script that is going to be run when using scripts.scripts_*2img.run()
        if selectable_scripts:
            start, end = selectable_scripts.args_from, selectable_scripts.args_to
            slot_len = max(0, end - start)
            incoming = list(request.script_args or [])
            if len(incoming) < slot_len:
                incoming.extend(default_script_args[start + len(incoming):end])
            elif len(incoming) > slot_len:
                incoming = incoming[:slot_len]
            script_args[start:end] = incoming
            script_args[0] = selectable_idx + 1

        # Now check for always on scripts
        if request.alwayson_scripts:
            for alwayson_script_name in request.alwayson_scripts.keys():
                arg_offset = 0
                max_arg_len = None
                try:
                    alwayson_script = self.get_script(alwayson_script_name, script_runner)
                except HTTPException:
                    alias = ALWAYSON_SCRIPT_ALIASES.get(str(alwayson_script_name).strip().lower())
                    if alias is None:
                        raise HTTPException(status_code=422, detail=f"always on script {alwayson_script_name} not found")
                    target_title, arg_offset, max_arg_len = alias
                    alwayson_script = self.get_script(target_title, script_runner)
                if alwayson_script is None:
                    raise HTTPException(status_code=422, detail=f"always on script {alwayson_script_name} not found")
                # Selectable script in always on script param check
                if alwayson_script.alwayson is False:
                    raise HTTPException(status_code=422, detail="Cannot have a selectable script in the always on scripts params")
                # always on script with no arg should always run so you don't really need to add them to the requests
                entry = request.alwayson_scripts[alwayson_script_name]
                if not isinstance(entry, dict):
                    raise HTTPException(status_code=422, detail=f"always on script {alwayson_script_name} entry must be an object")
                if "args" in entry:
                    incoming = entry["args"]
                    if not isinstance(incoming, (list, tuple)):
                        raise HTTPException(status_code=422, detail=f"always on script {alwayson_script_name} 'args' must be a list")
                    span = alwayson_script.args_to - (alwayson_script.args_from + arg_offset)
                    if max_arg_len is not None:
                        span = min(span, max_arg_len)
                    # min between arg length in scriptrunner and arg length in the request
                    for idx in range(0, min(max(span, 0), len(incoming))):
                        script_args[alwayson_script.args_from + arg_offset + idx] = incoming[idx]
        return script_args

    def apply_infotext(self, request, tabname, *, script_runner=None, mentioned_script_args=None):
        """Processes `infotext` field from the `request`, and sets other fields of the `request` according to what's in infotext.

        If request already has a field set, and that field is encountered in infotext too, the value from infotext is ignored.

        Additionally, fills `mentioned_script_args` dict with index: value pairs for script arguments read from infotext.
        """

        if not request.infotext:
            return {}

        possible_fields = infotext_utils.paste_fields[tabname]["fields"]
        set_fields = request.model_dump(exclude_unset=True)
        params = infotext_utils.parse_generation_parameters(request.infotext)

        def get_field_value(field, params):
            value = field.function(params) if field.function else infotext_utils.pasted_field_value(params, field.label)
            if value is None:
                return None

            if field.api in type(request).model_fields:
                target_type = field_type(type(request), field.api)
            else:
                target_type = type(field.component.value)

            if target_type == type(None):
                return None

            if isinstance(value, dict) and value.get('__type__') in ('generic_update', 'update'):  # a gr.update from Gradio 3 or 4 rather than a value
                value = value.get('value')

            # Infotext assigns fields after Pydantic validation.
            if field.api in ("seed", "subseed"):
                return parse_seed(value)

            if value is not None and isinstance(target_type, type) and not isinstance(value, target_type):
                if target_type is bool and isinstance(value, str):
                    value = value.strip().lower() not in ("", "false", "0", "no", "off", "none")
                else:
                    try:
                        value = target_type(value)
                    except (ValueError, TypeError) as exc:
                        raise HTTPException(status_code=422, detail=f"Invalid value for {field.api}: {value!r}") from exc

            return value

        ui_hires_sentinels = {
            "hr_checkpoint_name": "Use same checkpoint",
            "hr_sampler_name": "Use same sampler",
            "hr_scheduler": "Use same scheduler",
        }

        for field in possible_fields:
            if not field.api:
                continue

            if field.api in set_fields:
                continue

            value = get_field_value(field, params)
            if value is not None:
                if field.api in ui_hires_sentinels and value == ui_hires_sentinels[field.api]:
                    continue
                setattr(request, field.api, value)

        for label, name in (('Frames', 'frames'), ('FPS', 'fps'), ('Video upscaler', 'video_upscaler'), ('Video upscale by', 'video_upscale_by'), ('Duration', 'duration'), ('Lyrics', 'lyrics')):
            if name not in set_fields and params.get(label) is not None:
                try:
                    setattr(request, name, field_type(type(request), name)(params[label]))
                except (ValueError, TypeError) as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid value for {name}: {params[label]!r}") from exc

        for label, name in (('Hires Mu by resolution', 'hr_mu_by_resolution'), ('Hires Zero Terminal SNR', 'hr_ztsnr')):
            if name in type(request).model_fields and name not in set_fields and params.get(label) is not None:
                raw_bool = params[label]
                if isinstance(raw_bool, bool):
                    parsed_bool = raw_bool
                else:
                    norm = str(raw_bool).strip().lower()
                    if norm in ("true", "1", "yes", "on", "enabled"):
                        parsed_bool = True
                    elif norm in ("false", "0", "no", "off", "disabled"):
                        parsed_bool = False
                    else:
                        raise HTTPException(status_code=422, detail=f"Invalid value for {name}: {raw_bool!r}")
                setattr(request, name, parsed_bool)

        from modules_forge import family_hints
        if 'camera_pose' not in set_fields and params.get('Camera pose') in family_hints.CAMERA_POSES:
            request.camera_pose = params['Camera pose']

        from modules_forge.flow_match import read_infotext
        read_infotext(request, params, set_fields)

        if 'recipes' not in set_fields:
            from modules_forge import native_pipeline
            request.recipes = native_pipeline.pasted_recipes(params) or request.recipes

        if request.override_settings is None:
            request.override_settings = {}

        overridden_settings = infotext_utils.get_override_settings(params)
        for _, setting_name, value in overridden_settings:
            if setting_name not in request.override_settings:
                request.override_settings[setting_name] = value

        if script_runner is not None and mentioned_script_args is not None:
            indexes = {v: i for i, v in enumerate(script_runner.inputs)}
            script_fields = ((field, indexes[field.component]) for field in possible_fields if field.component in indexes)

            for field, index in script_fields:
                value = get_field_value(field, params)

                if value is None:
                    continue

                mentioned_script_args[index] = value

        return params

    def text2imgapi(self, txt2imgreq: models.StableDiffusionTxt2ImgProcessingAPI):
        task_id = txt2imgreq.force_task_id or create_task_id("txt2img")
        validate_family_request(txt2imgreq)

        script_runner = scripts.scripts_txt2img

        infotext_script_args = {}
        self.apply_infotext(txt2imgreq, "txt2img", script_runner=script_runner, mentioned_script_args=infotext_script_args)
        _validate_sampling_request(txt2imgreq)

        selectable_scripts, selectable_script_idx = self.get_selectable_script(txt2imgreq.script_name, script_runner)
        sampler, scheduler = sd_samplers.get_sampler_and_scheduler(txt2imgreq.sampler_name or txt2imgreq.sampler_index, txt2imgreq.scheduler)

        populate = txt2imgreq.model_copy(update={  # Override __init__ params
            "sampler_name": validate_sampler_name(sampler),
            "hr_checkpoint_name": None if txt2imgreq.hr_checkpoint_name == "Use same checkpoint" else txt2imgreq.hr_checkpoint_name,
            "hr_sampler_name": None if txt2imgreq.hr_sampler_name == "Use same sampler" else txt2imgreq.hr_sampler_name,
            "hr_scheduler": None if txt2imgreq.hr_scheduler == "Use same scheduler" else txt2imgreq.hr_scheduler,
            "do_not_save_samples": not txt2imgreq.save_images,
            "do_not_save_grid": not txt2imgreq.save_images,
        })
        if populate.sampler_name:
            populate.sampler_index = None  # prevent a warning later on

        if not populate.scheduler and scheduler != "Automatic":
            populate.scheduler = scheduler

        args = vars(populate)
        args.pop('script_name', None)
        args.pop('script_args', None) # will refeed them to the pipeline directly after initializing them
        args.pop('alwayson_scripts', None)
        args.pop('infotext', None)

        script_args = self.init_script_args(txt2imgreq, self.default_script_arg_txt2img, selectable_scripts, selectable_script_idx, script_runner, input_script_args=infotext_script_args)

        send_images = args.pop('send_images', True)
        args.pop('save_images', None)
        args.update(decode_family_images(args))

        def generate():
            with closing(StableDiffusionProcessingTxt2Img(sd_model=shared.sd_model, **args)) as p:
                p.is_api = True
                p.scripts = script_runner
                p.outpath_grids = opts.outdir_txt2img_grids
                p.outpath_samples = opts.outdir_txt2img_samples

                try:
                    shared.state.begin(job="scripts_txt2img")
                    start_task(task_id)
                    if selectable_scripts is not None:
                        p.script_args = script_args
                        processed = scripts.scripts_txt2img.run(p, *p.script_args) # Need to pass args as list here
                    else:
                        p.script_args = tuple(script_args) # Need to pass args as tuple here
                        processed = process_images(p)
                    return processed
                finally:
                    finish_task(task_id)
                    shared.state.end()
                    shared.total_tqdm.clear()

        add_task_to_queue(task_id)

        try:
            with self.queue_lock:
                processed = main_thread.run_and_wait_result(generate)
        except Exception:
            # decoding or building p can fail before start_task takes the task out of the queue
            pending_tasks.pop(task_id, None)
            raise

        b64images = list(map(encode_pil_to_base64, processed.images + api_extra_images(processed))) if send_images else []

        return models.TextToImageResponse(images=b64images, parameters=vars(txt2imgreq), info=processed.js(), **(api_media(processed) if send_images else {}))

    def img2imgapi(self, img2imgreq: models.StableDiffusionImg2ImgProcessingAPI):
        task_id = img2imgreq.force_task_id or create_task_id("img2img")
        validate_family_request(img2imgreq)

        init_images = img2imgreq.init_images
        if init_images is None:
            raise HTTPException(status_code=404, detail="Init image not found")

        mask = img2imgreq.mask
        if mask:
            mask = decode_base64_to_image(mask)

        script_runner = scripts.scripts_img2img

        infotext_script_args = {}
        self.apply_infotext(img2imgreq, "img2img", script_runner=script_runner, mentioned_script_args=infotext_script_args)
        _validate_sampling_request(img2imgreq)

        selectable_scripts, selectable_script_idx = self.get_selectable_script(img2imgreq.script_name, script_runner)
        sampler, scheduler = sd_samplers.get_sampler_and_scheduler(img2imgreq.sampler_name or img2imgreq.sampler_index, img2imgreq.scheduler)

        populate = img2imgreq.model_copy(update={  # Override __init__ params
            "sampler_name": validate_sampler_name(sampler),
            "do_not_save_samples": not img2imgreq.save_images,
            "do_not_save_grid": not img2imgreq.save_images,
            "mask": mask,
        })
        if populate.sampler_name:
            populate.sampler_index = None  # prevent a warning later on

        if not populate.scheduler and scheduler != "Automatic":
            populate.scheduler = scheduler

        args = vars(populate)
        args.pop('include_init_images', None)  # this is meant to be done by "exclude": True in model, but it's for a reason that I cannot determine.
        args.pop('script_name', None)
        args.pop('script_args', None)  # will refeed them to the pipeline directly after initializing them
        args.pop('alwayson_scripts', None)
        args.pop('infotext', None)

        script_args = self.init_script_args(img2imgreq, self.default_script_arg_img2img, selectable_scripts, selectable_script_idx, script_runner, input_script_args=infotext_script_args)

        send_images = args.pop('send_images', True)
        args.pop('save_images', None)
        args.update(decode_family_images(args))

        def generate(decoded_images):
            with closing(StableDiffusionProcessingImg2Img(sd_model=shared.sd_model, **args)) as p:
                p.init_images = decoded_images
                p.is_api = True
                p.scripts = script_runner
                p.outpath_grids = opts.outdir_img2img_grids
                p.outpath_samples = opts.outdir_img2img_samples

                try:
                    shared.state.begin(job="scripts_img2img")
                    start_task(task_id)
                    if selectable_scripts is not None:
                        p.script_args = script_args
                        processed = scripts.scripts_img2img.run(p, *p.script_args) # Need to pass args as list here
                    else:
                        p.script_args = tuple(script_args) # Need to pass args as tuple here
                        processed = process_images(p)
                    return processed
                finally:
                    finish_task(task_id)
                    shared.state.end()
                    shared.total_tqdm.clear()

        add_task_to_queue(task_id)

        try:
            with self.queue_lock:
                # decoded under the lock: queued requests must not all keep their images in RAM
                processed = main_thread.run_and_wait_result(generate, [decode_base64_to_image(x) for x in init_images])
        except Exception:
            # decoding or building p can fail before start_task takes the task out of the queue
            pending_tasks.pop(task_id, None)
            raise

        b64images = list(map(encode_pil_to_base64, processed.images + api_extra_images(processed))) if send_images else []

        if not img2imgreq.include_init_images:
            img2imgreq.init_images = None
            img2imgreq.mask = None

        return models.ImageToImageResponse(images=b64images, parameters=vars(img2imgreq), info=processed.js(), **(api_media(processed) if send_images else {}))

    def extras_single_image_api(self, req: models.ExtrasSingleImageRequest):
        reqDict = setUpscalers(req)

        reqDict['image'] = decode_base64_to_image(reqDict['image'])

        with self.queue_lock:
            result = postprocessing.run_extras(extras_mode=0, image_folder="", input_dir="", output_dir="", save_output=False, **reqDict)

        return models.ExtrasSingleImageResponse(image=encode_pil_to_base64(result[0][0]), html_info=result[1])

    def extras_batch_images_api(self, req: models.ExtrasBatchImagesRequest):
        reqDict = setUpscalers(req)

        image_list = reqDict.pop('imageList', [])
        image_folder = [decode_base64_to_image(x.data) for x in image_list]

        with self.queue_lock:
            result = postprocessing.run_extras(extras_mode=1, image_folder=image_folder, image="", input_dir="", output_dir="", save_output=False, **reqDict)

        return models.ExtrasBatchImagesResponse(images=list(map(encode_pil_to_base64, result[0])), html_info=result[1])

    def vision_models_api(self):
        from modules_forge import vision_tools

        tools = ("birefnet", "depth_anything_3", "moge", "lotus", "rtdetr", "sam3", "sam3d_body")
        return {tool: [name for name, _ in vision_tools.list_tool_models(tool)] for tool in tools}

    @staticmethod
    def _pil_b64_str(pil_img: Image.Image) -> str:
        if pil_img.mode == "RGBA":
            buf = BytesIO()
            images.save_png(pil_img, buf, compress_level=4)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        encoded = encode_pil_to_base64(pil_img)
        return encoded.decode("ascii") if isinstance(encoded, bytes) else encoded

    def vision_run_api(self, req: dict[str, Any] = Body(...)):
        from modules_forge import sam3d_body_tools, vision_tools

        tool = str(req.get("tool") or "").strip()
        supported = ("birefnet", "depth_anything_3", "moge", "lotus", "rtdetr", "sam3", "sam3d_body")
        if tool not in supported:
            raise HTTPException(status_code=422, detail=f"Unsupported vision tool: {tool!r}")

        image_b64 = req.get("image")
        if not image_b64 or not isinstance(image_b64, str):
            raise HTTPException(status_code=422, detail="Missing base64 'image' field")

        img = decode_base64_to_image(image_b64)
        model_path = req.get("model")
        extra: list[Image.Image] = []

        try:
            with self.queue_lock:
                if tool == "birefnet":
                    primary, mask_pils, info = vision_tools.run_birefnet(
                        [img],
                        model_path=model_path,
                        output_mode=str(req.get("output_mode", "rgba")),
                    )
                    if req.get("output_mode", "rgba") == "rgba" and req.get("also_save_mask"):
                        extra = mask_pils
                elif tool == "depth_anything_3":
                    primary, info = vision_tools.run_depth_anything_3(
                        [img],
                        model_path=model_path,
                        resolution=int(req.get("resolution", 504)),
                        resize_method=str(req.get("resize_method", "upper_bound_resize")),
                        output=str(req.get("output", "depth")),
                        normalization=str(req.get("normalization", "v2_style")),
                        apply_sky_clip=bool(req.get("apply_sky_clip", False)),
                        colored=bool(req.get("colored", False)),
                    )
                elif tool == "moge":
                    primary, info = vision_tools.run_moge(
                        [img],
                        model_path=model_path,
                        resolution_level=int(req.get("resolution_level", 9)),
                        fov_x_degrees=float(req.get("fov_x_degrees", 0.0)),
                        output=str(req.get("output", "depth")),
                        force_projection=bool(req.get("force_projection", True)),
                        apply_mask=bool(req.get("apply_mask", True)),
                    )
                elif tool == "lotus":
                    primary, info = vision_tools.run_lotus(
                        [img],
                        model_path=model_path,
                        vae_path=req.get("vae_path"),
                        resolution=int(req.get("resolution", 768)),
                    )
                elif tool == "rtdetr":
                    primary, _, info = vision_tools.run_rtdetr(
                        [img],
                        model_path=model_path,
                        threshold=float(req.get("threshold", 0.5)),
                        class_name=str(req.get("class_name", "all")),
                        max_detections=int(req.get("max_detections", 100)),
                        draw=bool(req.get("draw", True)),
                    )
                elif tool == "sam3":
                    primary, extra, _, info = vision_tools.run_sam3_detect(
                        [img],
                        model_path=model_path,
                        prompt=str(req.get("prompt", "")),
                        bboxes=req.get("bboxes"),
                        positive_coords=req.get("positive_coords"),
                        negative_coords=req.get("negative_coords"),
                        threshold=float(req.get("threshold", 0.5)),
                        refine_iterations=int(req.get("refine_iterations", 2)),
                        individual_masks=bool(req.get("individual_masks", False)),
                        output_mode=str(req.get("output_mode", "mask")),
                        max_detections=int(req.get("max_detections", 10)),
                    )
                else:
                    primary, info = sam3d_body_tools.run_sam3d_body(
                        [img],
                        model_path=model_path,
                        bboxes=req.get("bboxes"),
                        run_hand_refinement=bool(req.get("run_hand_refinement", True)),
                        apply_face_expression=bool(req.get("apply_face_expression", False)),
                        fov=float(req.get("fov", 0.0)),
                        render_style=str(req.get("render_style", "mesh_default")),
                        composite_background=bool(req.get("composite_background", False)),
                    )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "image": self._pil_b64_str(primary[0]),
            "extra_images": [self._pil_b64_str(x) for x in extra],
            "info": info,
        }

    def upscale_models_api(self):
        from modules_forge import sr_tools

        tools = (
            "seedvr2",
            "sd_x4_upscaler",
            "relayvsr",
            "pid",
            "hunyuan15_sr",
            "hunyuan15_latent_upsampler",
            "supir",
        )
        return {tool: [name for name, _ in sr_tools.list_sr_models(tool)] for tool in tools}

    def upscale_run_api(self, req: dict[str, Any] = Body(...)):
        import torch
        from modules_forge import sr_tools

        def _parse_float(name: str, default: float, *, positive: bool = False, min_value: float | None = None) -> float:
            if name not in req:
                return default
            raw = req[name]
            if raw is None or isinstance(raw, bool):
                raise HTTPException(status_code=422, detail=f"Invalid {name!r} field")
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid {name!r} field") from exc
            if not math.isfinite(val):
                raise HTTPException(status_code=422, detail=f"{name!r} must be a finite number")
            if positive and val <= 0:
                raise HTTPException(status_code=422, detail=f"{name!r} must be a positive finite number")
            if min_value is not None and val < min_value:
                raise HTTPException(status_code=422, detail=f"{name!r} must be >= {min_value}")
            return val

        def _parse_int(name: str, default: int, *, min_value: int | None = None) -> int:
            if name not in req:
                return default
            raw = req[name]
            if raw is None or isinstance(raw, bool):
                raise HTTPException(status_code=422, detail=f"Invalid {name!r} field")
            if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
                raise HTTPException(status_code=422, detail=f"Invalid {name!r} field")
            try:
                val = int(raw)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid {name!r} field") from exc
            if min_value is not None and val < min_value:
                raise HTTPException(status_code=422, detail=f"{name!r} must be >= {min_value}")
            return val

        tool = str(req.get("tool") or "").strip()
        supported = ("seedvr2", "sd_x4_upscaler", "relayvsr", "pid", "hunyuan15_sr", "supir")
        if tool not in supported:
            raise HTTPException(status_code=422, detail=f"Unsupported upscale tool: {tool!r}")

        video_b64 = req.get("video")
        image_b64 = req.get("image")
        if video_b64:
            if not isinstance(video_b64, str):
                raise HTTPException(status_code=422, detail="Invalid 'video' field")
            try:
                raw_vid = base64.b64decode(video_b64.split(",", 1)[1] if video_b64.startswith("data:") else video_b64)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Invalid base64 'video' payload") from exc
            try:
                frames_in, fps = media.read_video(BytesIO(raw_vid))
            except (ValueError, OSError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid video payload: {exc}") from exc
            if frames_in is None or frames_in.shape[0] == 0:
                raise HTTPException(status_code=422, detail="Video payload contains no decodable frames")
            src = frames_in
            is_video = True
        elif image_b64 and isinstance(image_b64, str):
            src = [decode_base64_to_image(image_b64)]
            fps = _parse_float("fps", media.FPS, positive=True)
            is_video = False
        else:
            raise HTTPException(status_code=422, detail="Missing base64 'image' or 'video' field")

        model_path = req.get("model")
        out_tensor = None

        if tool == "seedvr2":
            tool_kwargs = dict(
                model_path=model_path,
                vae_path=req.get("vae_path"),
                scale=_parse_float("scale", 2.0, positive=True),
                max_resolution=_parse_int("max_resolution", 0, min_value=0),
                color_correction=str(req.get("color_correction", "lab")),
                steps=_parse_int("steps", 1, min_value=1),
                cfg=_parse_float("cfg", 1.0, min_value=0.0),
                seed=_parse_int("seed", 42),
            )
        elif tool == "sd_x4_upscaler":
            tool_kwargs = dict(
                model_path=model_path,
                prompt=str(req.get("prompt", "")),
                negative_prompt=str(req.get("negative_prompt", "")),
                scale_ratio=_parse_float("scale_ratio", 4.0, positive=True),
                noise_augmentation=_parse_float("noise_augmentation", 0.0, min_value=0.0),
                steps=_parse_int("steps", 20, min_value=1),
                cfg=_parse_float("cfg", 7.0, min_value=0.0),
                sampler_name=str(req.get("sampler_name", "euler")),
                scheduler=str(req.get("scheduler", "normal")),
                seed=_parse_int("seed", 42),
            )
        elif tool == "pid":
            tool_kwargs = dict(
                model_path=model_path,
                vae_path=req.get("vae_path"),
                clip_path=req.get("clip_path"),
                prompt=str(req.get("prompt", "")),
                latent_format=str(req.get("latent_format", "flux")),
                degrade_sigma=_parse_float("degrade_sigma", 0.0, min_value=0.0),
                steps=_parse_int("steps", 4, min_value=1),
                cfg=_parse_float("cfg", 1.0, min_value=0.0),
                sampler_name=str(req.get("sampler_name", "euler")),
                scheduler=str(req.get("scheduler", "simple")),
                seed=_parse_int("seed", 42),
            )
        elif tool == "relayvsr":
            tool_kwargs = dict(
                model_path=model_path,
                vae_path=req.get("vae_path"),
                detail=_parse_float("detail", 1.0, min_value=0.0),
                steps=_parse_int("steps", 1, min_value=1),
                cfg=_parse_float("cfg", 1.0, min_value=0.0),
                sampler_name=str(req.get("sampler_name", "euler")),
                scheduler=str(req.get("scheduler", "simple")),
                seed=_parse_int("seed", 42),
            )
        elif tool == "hunyuan15_sr":
            tool_kwargs = dict(
                model_path=model_path,
                latent_upscaler_path=req.get("latent_upscaler_path"),
                vae_path=req.get("vae_path"),
                clip_paths=req.get("clip_paths"),
                prompt=str(req.get("prompt", "")),
                negative_prompt=str(req.get("negative_prompt", "")),
                width=_parse_int("width", 0, min_value=0),
                height=_parse_int("height", 0, min_value=0),
                scale=_parse_float("scale", 2.0, positive=True),
                noise_augmentation=_parse_float("noise_augmentation", 0.70, min_value=0.0),
                steps=_parse_int("steps", 4, min_value=1),
                cfg=_parse_float("cfg", 1.0, min_value=0.0),
                sampler_name=str(req.get("sampler_name", "euler")),
                scheduler=str(req.get("scheduler", "simple")),
                seed=_parse_int("seed", 42),
            )
        else:
            tool_kwargs = dict(
                model_path=model_path,
                base_checkpoint=req.get("base_checkpoint"),
                prompt=str(req.get("prompt", "")),
                negative_prompt=str(req.get("negative_prompt", "lowres, blurry, ugly")),
                scale=_parse_float("scale", 2.0, positive=True),
                strength_start=_parse_float("strength_start", 1.0, min_value=0.0),
                strength_end=_parse_float("strength_end", 1.0, min_value=0.0),
                restore_cfg=_parse_float("restore_cfg", 4.0, min_value=0.0),
                restore_cfg_s_tmin=_parse_float("restore_cfg_s_tmin", 0.05, min_value=0.0),
                steps=_parse_int("steps", 20, min_value=1),
                cfg=_parse_float("cfg", 5.0, min_value=0.0),
                sampler_name=str(req.get("sampler_name", "euler")),
                scheduler=str(req.get("scheduler", "karras")),
                seed=_parse_int("seed", 42),
            )

        try:
            with self.queue_lock:
                if tool == "seedvr2":
                    primary, out_tensor, info = sr_tools.run_seedvr2(src, **tool_kwargs)
                elif tool == "sd_x4_upscaler":
                    primary, info = sr_tools.run_sd_x4_upscaler(src, **tool_kwargs)
                elif tool == "pid":
                    primary, info = sr_tools.run_pid(src, **tool_kwargs)
                elif tool == "relayvsr":
                    primary, out_tensor, info = sr_tools.run_relayvsr(src, **tool_kwargs)
                elif tool == "hunyuan15_sr":
                    primary, out_tensor, info = sr_tools.run_hunyuan15_sr(src, **tool_kwargs)
                else:
                    primary, info = sr_tools.run_supir(src, **tool_kwargs)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        video_out_b64 = None
        if is_video and out_tensor is not None:
            uint8_frames = (out_tensor.detach().cpu().float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
            mp4_bytes = media.encode(media.MediaResult(kind="video", frames=uint8_frames, fps=float(fps), container="mp4"))
            video_out_b64 = base64.b64encode(mp4_bytes).decode("ascii")

        return {
            "image": self._pil_b64_str(primary[0]),
            "video": video_out_b64,
            "info": info,
        }

    def threed_models_api(self):
        from modules_forge import three_d_tools

        return three_d_tools.list_all_3d_models()

    def threed_run_api(self, req: dict[str, Any] = Body(...)):
        from modules_forge import three_d_tools

        tool = str(req.get("tool") or "").strip().lower()
        supported = ("hunyuan3d", "trellis2", "triposplat", "sv3d")
        if tool not in supported:
            raise HTTPException(status_code=422, detail=f"Unsupported 3D tool: {tool!r}")

        image_b64 = req.get("image")
        if not image_b64 or not isinstance(image_b64, str):
            raise HTTPException(status_code=422, detail="Missing base64 'image' field")

        img = decode_base64_to_image(image_b64)
        mask_b64 = req.get("mask")
        mask_img = decode_base64_to_image(mask_b64) if isinstance(mask_b64, str) and mask_b64 else None
        raw_views = req.get("views")
        views = {
            side: decode_base64_to_image(val)
            for side, val in raw_views.items()
            if side in ("left", "back", "right") and isinstance(val, str) and val
        } if isinstance(raw_views, dict) else None
        model_path = req.get("model")
        outdir = req.get("outdir")
        if outdir is not None:
            from modules_forge import mesh_export

            try:
                outdir = mesh_export.validate_3d_api_outdir(outdir)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            sampler_name = three_d_tools.validate_comfy_sampler(req.get("sampler_name"))
            scheduler = three_d_tools.validate_comfy_scheduler(
                req.get("scheduler"),
                default="karras" if tool == "sv3d" else "simple",
            )
            with self.queue_lock:
                if tool == "hunyuan3d":
                    out_path, raw_bytes, preview_pil, info = three_d_tools.run_hunyuan3d(
                        img,
                        model_path=model_path,
                        vae_path=req.get("vae_path"),
                        clip_vision_path=req.get("clip_vision_path"),
                        views=views,
                        latent_resolution=int(req.get("latent_resolution", 0)),
                        octree_resolution=int(req.get("octree_resolution", 256)),
                        num_chunks=int(req.get("num_chunks", 8000)),
                        threshold=float(req.get("threshold", 0.6)),
                        algorithm=str(req.get("algorithm", "surface net")),
                        steps=int(req.get("steps", 30)),
                        cfg=float(req.get("cfg", 5.5)),
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        seed=int(req.get("seed", 42)),
                        auto_remove_bg=bool(req.get("auto_remove_bg", False)),
                        outdir=outdir,
                    )
                    ext = "glb"
                elif tool == "trellis2":
                    out_path, raw_bytes, preview_pil, info = three_d_tools.run_trellis2(
                        img,
                        mask=mask_img,
                        model_path=model_path,
                        shape_vae_path=req.get("shape_vae_path"),
                        texture_vae_path=req.get("texture_vae_path"),
                        clip_vision_path=req.get("clip_vision_path"),
                        resolution=int(req.get("resolution", 512)),
                        generate_texture=bool(req.get("generate_texture", True)),
                        steps=int(req.get("steps", 12)),
                        cfg=float(req.get("cfg", 7.5)),
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        seed=int(req.get("seed", 42)),
                        auto_remove_bg=bool(req.get("auto_remove_bg", True)),
                        outdir=outdir,
                    )
                    ext = "glb"
                elif tool == "triposplat":
                    out_path, raw_bytes, preview_pil, info = three_d_tools.run_triposplat(
                        img,
                        mask=mask_img,
                        model_path=model_path,
                        vae_path=req.get("vae_path"),
                        ref_vae_path=req.get("ref_vae_path"),
                        clip_vision_path=req.get("clip_vision_path"),
                        erode_radius=int(req.get("erode_radius", 1)),
                        preprocess_size=int(req.get("preprocess_size", 1024)),
                        num_gaussians=int(req.get("num_gaussians", 262144)),
                        steps=int(req.get("steps", 20)),
                        cfg=float(req.get("cfg", 5.0)),
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        seed=int(req.get("seed", 42)),
                        auto_remove_bg=bool(req.get("auto_remove_bg", True)),
                        outdir=outdir,
                    )
                    ext = "ply"
                else:
                    out_path, raw_bytes, preview_pil, info = three_d_tools.run_sv3d(
                        img,
                        model_path=model_path,
                        width=int(req.get("width", 576)),
                        height=int(req.get("height", 576)),
                        video_frames=int(req.get("video_frames", 21)),
                        elevation=float(req.get("elevation", 0.0)),
                        min_cfg=float(req.get("min_cfg", 1.0)),
                        fps=float(req.get("fps", 7.0)),
                        steps=int(req.get("steps", 20)),
                        cfg=float(req.get("cfg", 2.5)),
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        seed=int(req.get("seed", 42)),
                        outdir=outdir,
                    )
                    ext = "mp4"
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "format": ext,
            "file_path": out_path,
            "data": base64.b64encode(raw_bytes).decode("ascii"),
            "preview_image": self._pil_b64_str(preview_pil) if preview_pil is not None else None,
            "info": info,
        }

    def pnginfoapi(self, req: models.PNGInfoRequest):
        image = decode_base64_to_image(req.image.strip())
        if image is None:
            return models.PNGInfoResponse(info="")

        geninfo, items = images.read_info_from_image(image)
        if geninfo is None:
            geninfo = ""

        params = infotext_utils.parse_generation_parameters(geninfo)
        script_callbacks.infotext_pasted_callback(geninfo, params)

        return models.PNGInfoResponse(info=geninfo, items=items, parameters=params)

    def progressapi(self, req: models.ProgressRequest = Depends()):
        # copy from check_progress_call of ui.py

        if shared.state.job_count == 0:
            return models.ProgressResponse(progress=0, eta_relative=0, state=shared.state.dict(), textinfo=shared.state.textinfo)

        # avoid dividing zero
        progress = 0.01

        if shared.state.job_count > 0:
            progress += shared.state.job_no / shared.state.job_count
        if shared.state.sampling_steps > 0:
            progress += 1 / shared.state.job_count * shared.state.sampling_step / shared.state.sampling_steps

        time_since_start = time.time() - shared.state.time_start
        eta = (time_since_start/progress)
        eta_relative = eta-time_since_start

        progress = min(progress, 1)

        shared.state.set_current_image()

        current_image = None
        if shared.state.current_image and not req.skip_current_image:
            current_image = encode_pil_to_base64(shared.state.current_image)

        return models.ProgressResponse(progress=progress, eta_relative=eta_relative, state=shared.state.dict(), current_image=current_image, textinfo=shared.state.textinfo, current_task=current_task)

    def interrogateapi(self, interrogatereq: models.InterrogateRequest):
        image_b64 = interrogatereq.image
        if image_b64 is None:
            raise HTTPException(status_code=404, detail="Image not found")

        img = decode_base64_to_image(image_b64)
        img = img.convert('RGB')

        # Override object param
        with self.queue_lock:
            if interrogatereq.model == "clip":
                processed = shared.interrogator.interrogate(img)
            elif interrogatereq.model == "deepdanbooru":
                processed = deepbooru.model.tag(img)
            else:
                raise HTTPException(status_code=404, detail="Model not found")

        return models.InterrogateResponse(caption=processed)

    def interruptapi(self):
        shared.state.interrupt()

        return {}

    def unloadapi(self):
        from contextlib import nullcontext
        with (getattr(self, "queue_lock", None) or nullcontext()):
            sd_models.unload_model_weights()

        return {}

    def reloadapi(self):
        from contextlib import nullcontext
        with (getattr(self, "queue_lock", None) or nullcontext()):
            sd_models.reload_model_weights()
            if sd_models.model_data.sd_model is not None:
                sd_models.send_model_to_device(sd_models.model_data.sd_model)

        return {}

    def skip(self):
        shared.state.skip()

    def get_config(self):
        options = {}
        for key in shared.opts.data.keys():
            metadata = shared.opts.data_labels.get(key)
            if(metadata is not None):
                options.update({key: shared.opts.data.get(key, shared.opts.data_labels.get(key).default)})
            else:
                options.update({key: shared.opts.data.get(key, None)})

        # as pydantic 1 answered: the values of opts.data go through the model, the other options keep their default as
        # it is, where pydantic 2 would write the int default of a float option as a float
        values = self.options_model.model_validate(options)
        return JSONResponse(jsonable_encoder({k: getattr(values, k) if k in values.model_fields_set else field.default for k, field in self.options_model.model_fields.items()}))

    def set_config(self, req: dict[str, Any]):
        from modules.call_queue import manual_model_selection
        with manual_model_selection(req):
            return Api._set_config(req)

    @staticmethod
    def _set_config(req):
        req = _flow_match_options(req)
        _validate_stage_options(req)
        if "control_net_model_cache_size" in req:
            req = {**req, "control_net_model_cache_size": int(req["control_net_model_cache_size"])}
        for k, v in req.items():
            if k not in shared.opts.data_labels:
                raise HTTPException(status_code=422, detail=f"Unknown option: {k}")
            info = shared.opts.data_labels[k]
            if k in ("strip_whitespaces", "sdxl_zero_neg", "video_player_auto") and not isinstance(v, bool):
                raise HTTPException(status_code=422, detail=f"{k} must be a boolean")
            if k == "alpha_threshold" and (type(v) not in (int, float) or not 0 <= v <= 255 or int(v) != v):
                raise HTTPException(status_code=422, detail="alpha_threshold must be an integer between 0 and 255")
            if k == "video_profile" and v not in media.VIDEO_PROFILES:
                raise HTTPException(status_code=422, detail="video_profile must be Automatic, baseline, main or high")
            if k == "reference_max_side":
                from modules_forge.qwen21 import reference_side_limit
                try:
                    reference_side_limit(v)
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
            if k == "sd_model_checkpoint" and v is not None and not isinstance(v, str):
                raise HTTPException(status_code=422, detail="sd_model_checkpoint must be a string")
            if hasattr(info, "default") and info.default is not None and not shared.opts.same_type(v, info.default):
                raise HTTPException(status_code=422, detail=f"Invalid type for option {k}")

        message = family_controls.role_error(req)
        if message is not None:
            raise HTTPException(status_code=422, detail=message)
        checkpoint_name = req.get("sd_model_checkpoint", None)
        if checkpoint_name is not None and checkpoint_name not in sd_models.checkpoint_aliases:
            raise RuntimeError(f"model {checkpoint_name!r} not found")

        if getattr(shared.cmd_opts, "freeze_settings", False):
            raise HTTPException(status_code=403, detail="changing settings is disabled")

        raw_frozen_sections = getattr(shared.cmd_opts, "freeze_settings_in_sections", None)
        frozen_sections = [s.strip() for s in raw_frozen_sections.split(",")] if raw_frozen_sections is not None else None
        raw_frozen_keys = getattr(shared.cmd_opts, "freeze_specific_settings", None)
        frozen_keys = [s.strip() for s in raw_frozen_keys.split(",")] if raw_frozen_keys is not None else None

        for k, v in req.items():
            info = shared.opts.data_labels[k]
            if v == shared.opts.data.get(k, getattr(info, "default", None)):
                continue
            if getattr(info, "do_not_save", False) or getattr(info, "restrict_api", False):
                continue
            comp_args = getattr(info, "component_args", None)
            if isinstance(comp_args, dict) and comp_args.get("visible", True) is False:
                continue
            section = getattr(info, "section", None)
            if frozen_sections is not None and section:
                section_key, section_name = section[0], section[1]
                if section_key in frozen_sections:
                    raise HTTPException(
                        status_code=403,
                        detail=f"not possible to set '{k}' because settings in section '{section_name}' ({section_key}) are frozen with --freeze-settings-in-sections",
                    )
            if frozen_keys is not None and k in frozen_keys:
                raise HTTPException(
                    status_code=403,
                    detail=f"not possible to set '{k}' because this setting is frozen with --freeze-specific-settings",
                )

        ckpt_opt = shared.opts.data_labels.get("sd_model_checkpoint")
        target_info = sd_models.checkpoint_aliases.get(checkpoint_name) if checkpoint_name is not None else None
        current_info = getattr(sd_models.model_data.sd_model, "sd_checkpoint_info", None)
        checkpoint_switching = (
            checkpoint_name is not None
            and checkpoint_name != shared.opts.data.get("sd_model_checkpoint")
            and ckpt_opt is not None
            and not ckpt_opt.do_not_save
            and not ckpt_opt.restrict_api
            and (
                current_info is None
                or target_info is None
                or getattr(target_info, "filename", None) != getattr(current_info, "filename", None)
            )
        )

        applied = []

        def _apply_one(key, val, *, run_callbacks=True):
            had_key = key in shared.opts.data
            old_val = shared.opts.data.get(key)
            changed = shared.opts.set(key, val, is_api=True, run_callbacks=run_callbacks)
            if changed:
                applied.append((key, had_key, old_val))

        def _rollback():
            for key, had_key, old_val in reversed(applied):
                if had_key:
                    shared.opts.data[key] = old_val
                else:
                    shared.opts.data.pop(key, None)

        try:
            if checkpoint_switching:
                for k, v in req.items():
                    if k in CHECKPOINT_LOAD_OPTIONS:
                        _apply_one(k, v, run_callbacks=False)
                _apply_one("sd_model_checkpoint", checkpoint_name, run_callbacks=True)
                for k, v in req.items():
                    if k != "sd_model_checkpoint" and k not in CHECKPOINT_LOAD_OPTIONS:
                        _apply_one(k, v, run_callbacks=True)
            else:
                for k, v in req.items():
                    _apply_one(k, v, run_callbacks=True)

            shared.opts.save(shared.config_filename)
        except AssertionError as exc:
            _rollback()
            raise HTTPException(status_code=403, detail=str(exc) or "Setting is frozen") from exc
        except Exception:
            _rollback()
            raise

        return

    def get_cmd_flags(self):
        redacted = {}
        for k, v in vars(shared.cmd_opts).items():
            if isinstance(v, Path):
                redacted[k] = str(v)
            elif isinstance(v, list):
                redacted[k] = [getattr(x, "value", str(x)) if not isinstance(x, (str, int, float, bool)) else x for x in v]
            elif isinstance(v, enum.Enum):
                redacted[k] = v.value
            else:
                redacted[k] = v
        for secret_key in ("api_auth", "gradio_auth", "gradio_auth_path", "ngrok", "tls_keyfile", "tls_keyfile_password"):
            if redacted.get(secret_key):
                redacted[secret_key] = "***"
        ngrok_opts = redacted.get("ngrok_options")
        if isinstance(ngrok_opts, dict) and ngrok_opts:
            redacted["ngrok_options"] = {k: "***" for k in ngrok_opts}
        return redacted

    def get_samplers(self):
        allowed = family_controls.native_lists(family_controls.loaded()[1])[0]
        return [{"name": sampler[0], "aliases":sampler[2], "options":sampler[3]} for sampler in sd_samplers.all_samplers if allowed is None or sampler[0] in allowed]

    def get_schedulers(self):
        allowed = family_controls.native_lists(family_controls.loaded()[1])[1]
        return [
            {
                "name": scheduler.name,
                "label": scheduler.label,
                "aliases": scheduler.aliases,
                "default_rho": scheduler.default_rho,
                "need_inner_model": scheduler.need_inner_model,
            }
            for scheduler in sd_schedulers.schedulers if allowed is None or scheduler.label in allowed]

    def get_upscalers(self):
        upscalers = list(getattr(shared, "sd_upscalers", []) or [])
        return [
            {
                "name": upscaler.name,
                "model_name": upscaler.scaler.model_name,
                "model_path": upscaler.data_path,
                "model_url": None,
                "scale": upscaler.scale,
            }
            for upscaler in upscalers
        ]

    def get_latent_upscale_modes(self):
        return [
            {
                "name": upscale_mode,
            }
            for upscale_mode in [*(shared.latent_upscale_modes or {})]
        ]

    def get_sd_models(self):
        import modules.sd_models as sd_models

        def _safe_config(ckpt):
            if not model_dirs.is_path_volume_available(getattr(ckpt, "filename", None), fresh=False):
                return None
            try:
                return find_checkpoint_config_near_filename(ckpt)
            except OSError:
                return None

        ckpts = list(sd_models.checkpoints_list.values())
        return [{"title": x.title, "model_name": x.model_name, "hash": x.shorthash, "sha256": x.sha256, "filename": x.filename, "config": _safe_config(x)} for x in ckpts]

    def get_sd_vaes(self):
        import modules.sd_vae as sd_vae
        vaes = list(sd_vae.vae_dict.items())
        return [{"model_name": k, "filename": v} for k, v in vaes]

    def get_face_restorers(self):
        return [{"name":x.name(), "cmd_dir": getattr(x, "cmd_dir", None)} for x in shared.face_restorers]

    def get_realesrgan_models(self):
        return [{"name":x.name,"path":x.data_path, "scale":x.scale} for x in get_realesrgan_models(None)]

    def get_prompt_styles(self):
        styleList = []
        for k in shared.prompt_styles.styles:
            style = shared.prompt_styles.styles[k]
            styleList.append({"name":style[0], "prompt": style[1], "negative_prompt": style[2]})

        return styleList

    def get_embeddings(self):
        db = sd_hijack.model_hijack.embedding_db

        def convert_embedding(embedding):
            return {
                "step": embedding.step,
                "sd_checkpoint": embedding.sd_checkpoint,
                "sd_checkpoint_name": embedding.sd_checkpoint_name,
                "shape": embedding.shape,
                "vectors": embedding.vectors,
            }

        def convert_embeddings(embeddings_list):
            return {embedding.name: convert_embedding(embedding) for embedding in embeddings_list}

        loaded_snapshot = list(db.word_embeddings.values())
        skipped_snapshot = list(db.skipped_embeddings.values())
        return {
            "loaded": convert_embeddings(loaded_snapshot),
            "skipped": convert_embeddings(skipped_snapshot),
        }

    def refresh_embeddings(self):
        model_dirs.invalidate_probe_cache()
        sd_hijack.model_hijack.embedding_db.load_textual_inversion_embeddings(force_reload=True)

    def refresh_checkpoints(self):
        shared.refresh_checkpoints()

    def refresh_vae(self):
        shared_items.refresh_vae_list()


    def get_memory(self):
        try:
            import os
            import psutil
            process = psutil.Process(os.getpid())
            res = process.memory_info() # only rss is cross-platform guaranteed so we dont rely on other values
            ram_total = 100 * res.rss / process.memory_percent() # and total memory is calculated as actual value is not cross-platform safe
            ram = { 'free': ram_total - res.rss, 'used': res.rss, 'total': ram_total }
        except Exception as err:
            ram = { 'error': f'{err}' }
        try:
            import torch
            if torch.cuda.is_available():
                s = torch.cuda.mem_get_info()
                system = { 'free': s[0], 'used': s[1] - s[0], 'total': s[1] }
                s = dict(torch.cuda.memory_stats(shared.device))
                allocated = { 'current': s['allocated_bytes.all.current'], 'peak': s['allocated_bytes.all.peak'] }
                reserved = { 'current': s['reserved_bytes.all.current'], 'peak': s['reserved_bytes.all.peak'] }
                active = { 'current': s['active_bytes.all.current'], 'peak': s['active_bytes.all.peak'] }
                inactive = { 'current': s['inactive_split_bytes.all.current'], 'peak': s['inactive_split_bytes.all.peak'] }
                warnings = { 'retries': s['num_alloc_retries'], 'oom': s['num_ooms'] }
                cuda = {
                    'system': system,
                    'active': active,
                    'allocated': allocated,
                    'reserved': reserved,
                    'inactive': inactive,
                    'events': warnings,
                }
            else:
                cuda = {'error': 'unavailable'}
        except Exception as err:
            cuda = {'error': f'{err}'}
        return models.MemoryResponse(ram=ram, cuda=cuda)

    def get_extensions_list(self):
        from modules import extensions
        extensions.list_extensions()
        ext_list = []
        for ext in extensions.extensions:
            ext: extensions.Extension
            ext.read_info_from_repo()
            if ext.remote is not None:
                ext_list.append({
                    "name": ext.name,
                    "remote": ext.remote,
                    "branch": ext.branch,
                    "commit_hash":ext.commit_hash,
                    "commit_date":str(ext.commit_date),
                    "version":ext.version,
                    "enabled":ext.enabled
                })
        return ext_list

    def launch(self, server_name, port, root_path):
        self.app.include_router(self.router)
        uvicorn.run(
            self.app,
            host=server_name,
            port=port,
            timeout_keep_alive=shared.cmd_opts.timeout_keep_alive,
            root_path=root_path,
            ssl_keyfile=shared.cmd_opts.tls_keyfile,
            ssl_certfile=shared.cmd_opts.tls_certfile
        )

    def kill_webui(self):
        restart.stop_program()

    def restart_webui(self):
        if restart.is_restartable():
            restart.restart_program()
        return Response(status_code=501)

    def stop_webui(request):
        shared.state.server_command = "stop"
        return Response("Stopping.")

