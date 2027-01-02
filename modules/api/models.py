import argparse
import copy
import enum
import inspect
from pathlib import Path

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool, StrictStr, create_model
from typing import Annotated, Any, Optional, Literal, Union
from inflection import underscore
from modules.paths_internal import normalized_filepath
from modules.processing import StableDiffusionProcessingTxt2Img, StableDiffusionProcessingImg2Img
from modules.seed_utils import parse_seed
from modules.shared import sd_upscalers, opts, parser
from modules_forge import family_hints

API_NOT_ALLOWED = [
    "self",
    "kwargs",
    "sd_model",
    "outpath_samples",
    "outpath_grids",
    "sampler_index",
    # "do_not_save_samples",
    # "do_not_save_grid",
    "extra_generation_params",
    "overlay_images",
    "do_not_reload_embeddings",
    "seed_enable_extras",
    "prompt_for_display",
    "sampler_noise_scheduler_override",
    "ddim_discretize"
]

# pydantic 1 turned a number or a bool into its text in a str field: the options of a sampler hold bools, the port flag
# is an int and settings can hold numbers
NumberAsStr = Annotated[str, BeforeValidator(lambda v: str(v) if isinstance(v, (int, float)) else v)]


class ModelDef(BaseModel):
    """Assistance Class for Pydantic Dynamic Model Generation"""

    field: str
    field_alias: str
    field_type: Any
    field_value: Any
    field_exclude: bool = False
    field_description: Optional[str] = None


class PydanticModelGenerator:
    """
    Takes in created classes and stubs them out in a way FastAPI/Pydantic is happy about:
    source_data is a snapshot of the default values produced by the class
    params are the names of the actual keys required by __init__
    """

    def __init__(
        self,
        model_name: str = None,
        class_instance = None,
        additional_fields = None,
    ):
        def field_type_generator(k, v):
            field_type = v.annotation

            if field_type == 'Image':
                # images are sent as base64 strings via API
                field_type = 'str'
            elif k in ("seed", "subseed"):
                field_type = Annotated[field_type, BeforeValidator(parse_seed)]

            return Optional[field_type]

        def merge_class_params(class_):
            all_classes = list(filter(lambda x: x is not object, inspect.getmro(class_)))
            parameters = {}
            for classes in all_classes:
                parameters = {**parameters, **inspect.signature(classes.__init__).parameters}
            return parameters

        self._model_name = model_name
        self._class_data = merge_class_params(class_instance)

        self._model_def = [
            ModelDef(
                field=underscore(k),
                field_alias=k,
                field_type=field_type_generator(k, v),
                field_value=None if isinstance(v.default, property) else v.default
            )
            for (k,v) in self._class_data.items() if k not in API_NOT_ALLOWED
        ]

        for fields in additional_fields:
            self._model_def.append(ModelDef(
                field=underscore(fields["key"]),
                field_alias=fields["key"],
                field_type=fields["type"],
                field_value=fields["default"],
                field_exclude=fields["exclude"] if "exclude" in fields else False,
                field_description=fields.get("description")))

    def generate_model(self):
        """
        Creates a pydantic BaseModel
        from the json and overrides provided at initialization
        """
        fields = {
            d.field: (d.field_type, Field(default=d.field_value, alias=d.field_alias, exclude=d.field_exclude, description=d.field_description)) for d in self._model_def
        }
        DynamicModel = create_model(self._model_name, __config__=ConfigDict(populate_by_name=True, frozen=False), **fields)
        return DynamicModel

def flow_match_fields(prefix=""):
    from modules_forge.flow_match import FLAGS

    return [{"key": prefix + flag, "type": Optional[StrictBool], "default": None,
             "description": "FlowMatch only. Choose at most one sigma curve. Dynamic uses Neo's neutral shift."}
            for flag in FLAGS]


FAMILY_FIELDS = [
    *flow_match_fields(),
    {"key": "prompt", "type": Optional[str | list[str]], "default": "", "description": "the prompt, or a list with one prompt per image, batch_size times n_iter prompts long"},
    {"key": "variant", "type": Optional[str], "default": None, "description": "variant of the model family, one of the variants its descriptor names"},
    {"key": "recipes", "type": Optional[dict[str, Any]], "default": None, "description": "family recipes by name: null or false turns one off, true keeps its defaults, an object sets its arguments"},
    {"key": "shift", "type": Optional[float], "default": None, "description": "shift of a flow model or mu of a flux model; without it the model class value applies"},
    {"key": "mu_by_resolution", "type": Optional[bool], "default": None, "description": "mu from the image size, for the variants that declare it"},
    {"key": "ztsnr", "type": Optional[bool], "default": None, "description": "enable or disable zero terminal SNR on a discrete v-prediction model; without it the checkpoint value applies"},
    {"key": "frames", "type": Optional[Annotated[int, Field(ge=1)]], "default": None, "description": "frames of a video model, rounded up to the frame rule of the family"},
    {"key": "fps", "type": Optional[Annotated[float, Field(gt=0)]], "default": None, "description": "frames per second of a video model"},
    {"key": "video_upscaler", "type": Optional[str], "default": None, "description": "upscaler for the frames of a video model, a name from /sdapi/v1/upscalers: it runs on the decoded frames before the video is saved, the audio is kept"},
    {"key": "video_upscale_by", "type": Optional[Annotated[float, Field(ge=1, le=8)]], "default": None, "description": "factor of the video upscaler, 1 to 8 as ComfyUI's ImageScaleBy (the UI slider goes to 4), 2 when the request names an upscaler and no factor"},
    {"key": "first_frame", "type": Optional[str], "default": None, "description": "first frame of a video model as a base64 image, like init_images"},
    {"key": "last_frame", "type": Optional[str], "default": None, "description": "last frame of a video model as a base64 image, like init_images"},
    {"key": "reference_images", "type": Optional[list[str]], "default": None, "description": "reference images as base64 images, for the family recipes that take them"},
    {"key": "reference_videos", "type": Optional[list[str]], "default": None, "description": "reference videos as base64 video files, for the family recipes that take them: their frames are read like LoadVideo, at their own frame rate"},
    {"key": "reference_video_audios", "type": Optional[list[Optional[str]]], "default": None, "description": "soundtracks of the reference videos as base64 audio files, read like LoadAudio: the one at each position goes with the video at the same position, null for none"},
    {"key": "reference_audios", "type": Optional[list[str]], "default": None, "description": "reference audios as base64 audio files, for the family recipes that take them: read like LoadAudio"},
    {"key": "stage_sigmas", "type": Optional[list[StrictStr | list[float]]], "default": None, "description": "sigmas of each stage of a family that samples in stages, like ManualSigmas: one text or list of numbers per stage, in place of the ones of the family"},
    {"key": "control_video", "type": Optional[str], "default": None, "description": "control video as a base64 video file, for the video conditioning recipes that take it: its frames are read like LoadVideo"},
    {"key": "pose_video", "type": Optional[str], "default": None, "description": "pose video as a base64 video file, for the video conditioning recipes that take it: its frames are read like LoadVideo"},
    {"key": "face_video", "type": Optional[str], "default": None, "description": "face video as a base64 video file, for the video conditioning recipes that take it: its frames are read like LoadVideo"},
    {"key": "background_video", "type": Optional[str], "default": None, "description": "background video as a base64 video file, for the video conditioning recipes that take it: its frames are read like LoadVideo"},
    {"key": "character_mask", "type": Optional[str], "default": None, "description": "character mask as a base64 video or image file, for the video conditioning recipes that take it: a mask of 1 minus its alpha channel when the alpha varies over the file, as the MASK of LoadImage, else of the luminance of each frame"},
    {"key": "camera_pose", "type": Optional[Literal[family_hints.CAMERA_POSES]], "default": None, "description": f"camera motion for the video conditioning recipes that take it, one of {', '.join(family_hints.CAMERA_POSES)}"},
    {"key": "duration", "type": Optional[Annotated[float, Field(gt=0)]], "default": None, "description": "seconds of audio for a model that makes only audio, the duration of the family defaults without it"},
    {"key": "lyrics", "type": Optional[str], "default": "", "description": "lyrics for a model that makes only audio, for the family recipes that take them"},
    {"key": "easycache_mode", "type": Optional[Literal["Off", "EasyCache", "LazyCache", "ForecastCache"]], "default": None, "description": "step caching recipe: Off leaves sampling untouched, EasyCache, LazyCache, or ForecastCache enables step caching"},
    {"key": "easycache_reuse_threshold", "type": Optional[Annotated[float, Field(ge=0.0, le=3.0)]], "default": None, "description": "threshold for reusing cached denoising steps in EasyCache/LazyCache/ForecastCache"},
    {"key": "easycache_start_percent", "type": Optional[Annotated[float, Field(ge=0.0, le=1.0)]], "default": None, "description": "relative sampling position to start EasyCache/LazyCache/ForecastCache"},
    {"key": "easycache_end_percent", "type": Optional[Annotated[float, Field(ge=0.0, le=1.0)]], "default": None, "description": "relative sampling position to stop EasyCache/LazyCache/ForecastCache"},
    {"key": "easycache_max_skip", "type": Optional[Annotated[int, Field(ge=1, le=100)]], "default": None, "description": "maximum consecutive forecast steps when easycache_mode is ForecastCache"},
    {"key": "easycache_verbose", "type": Optional[bool], "default": None, "description": "whether to log verbose EasyCache/LazyCache information"},
    {"key": "low_noise_expert", "type": Optional[str], "default": None, "description": "low-noise diffusion model expert for two-stage dual-expert sampling (checkpoint title, diffusion model filename, or path)"},
    {"key": "expert_boundary", "type": Optional[Annotated[float, Field(ge=0.0, le=1.0)]], "default": None, "description": "boundary at which dual-expert sampling hands off from high-noise to low-noise expert"},
    {"key": "expert_split", "type": Optional[Literal["sigma", "step"]], "default": None, "description": "how expert_boundary splits sampling: sigma crosses below boundary, step splits by fraction of steps"},
    {"key": "low_noise_cfg", "type": Optional[Annotated[float, Field(ge=0.0)]], "default": None, "description": "CFG scale for the low-noise expert stage (null or 0 uses the request cfg_scale)"},
]

StableDiffusionTxt2ImgProcessingAPI = PydanticModelGenerator(
    "StableDiffusionProcessingTxt2Img",
    StableDiffusionProcessingTxt2Img,
    [
        {"key": "sampler_index", "type": str, "default": "Euler"},
        {"key": "script_name", "type": Optional[str], "default": None},
        {"key": "script_args", "type": list, "default": []},
        {"key": "send_images", "type": bool, "default": True},
        {"key": "save_images", "type": bool, "default": False},
        {"key": "alwayson_scripts", "type": dict, "default": {}},
        {"key": "force_task_id", "type": Optional[str], "default": None},
        {"key": "infotext", "type": Optional[str], "default": None},
        *flow_match_fields("hr_"),
        {"key": "hr_shift", "type": Optional[float], "default": None, "description": "shift of a flow model or mu of a flux model for the hires pass; without it the first pass value applies"},
        {"key": "hr_mu_by_resolution", "type": Optional[bool], "default": None, "description": "enable or disable mu from the hires image size; without it the first pass setting applies"},
        {"key": "hr_ztsnr", "type": Optional[bool], "default": None, "description": "enable or disable zero terminal SNR on a discrete v-prediction model for the hires pass; without it the first pass setting applies"},
        *FAMILY_FIELDS,
    ]
).generate_model()

StableDiffusionImg2ImgProcessingAPI = PydanticModelGenerator(
    "StableDiffusionProcessingImg2Img",
    StableDiffusionProcessingImg2Img,
    [
        {"key": "sampler_index", "type": str, "default": "Euler"},
        {"key": "init_images", "type": Optional[list], "default": None},
        {"key": "denoising_strength", "type": float, "default": 0.75},
        {"key": "mask", "type": Optional[str], "default": None},
        {"key": "include_init_images", "type": bool, "default": False, "exclude" : True},
        {"key": "script_name", "type": Optional[str], "default": None},
        {"key": "script_args", "type": list, "default": []},
        {"key": "send_images", "type": bool, "default": True},
        {"key": "save_images", "type": bool, "default": False},
        {"key": "alwayson_scripts", "type": dict, "default": {}},
        {"key": "force_task_id", "type": Optional[str], "default": None},
        {"key": "infotext", "type": Optional[str], "default": None},
        *FAMILY_FIELDS,
    ]
).generate_model()

class MediaItem(BaseModel):
    data: str = Field(title="Data", description="Base64 MP4 or MKV video with optional AAC, or a standalone audio file.")
    mime: str = Field(title="MIME type", description="video/mp4 or video/x-matroska for video, audio/flac, audio/wav or audio/mpeg for audio")
    fps: Optional[float] = Field(default=None, title="FPS", description="frames per second of a video")
    frames: Optional[int] = Field(default=None, title="Frames", description="number of frames of a video")
    sample_rate: Optional[int] = Field(default=None, title="Sample rate", description="sample rate of an audio or of the audio track of a video, null for a video without sound")

class TextToImageResponse(BaseModel):
    images: Optional[list[str]] = Field(default=None, title="Image", description="The generated image in base64 format.")
    parameters: dict
    info: str
    videos: list[MediaItem] = Field(default=[], title="Videos", description="one per image of a video model, whose first frame is that image in images")
    audios: list[MediaItem] = Field(default=[], title="Audios", description="the results of a model that makes only audio")

class ImageToImageResponse(BaseModel):
    images: Optional[list[str]] = Field(default=None, title="Image", description="The generated image in base64 format.")
    parameters: dict
    info: str
    videos: list[MediaItem] = Field(default=[], title="Videos", description="one per image of a video model, whose first frame is that image in images")
    audios: list[MediaItem] = Field(default=[], title="Audios", description="the results of a model that makes only audio")

class ExtrasBaseRequest(BaseModel):
    resize_mode: Literal[0, 1] = Field(default=0, title="Resize Mode", description="Sets the resize mode: 0 to upscale by upscaling_resize amount, 1 to upscale up to upscaling_resize_h x upscaling_resize_w.")
    show_extras_results: bool = Field(default=True, title="Show results", description="Should the backend return the generated image?")
    gfpgan_visibility: float = Field(default=0, title="GFPGAN Visibility", ge=0, le=1, allow_inf_nan=False, description="Sets the visibility of GFPGAN, values should be between 0 and 1.")
    codeformer_visibility: float = Field(default=0, title="CodeFormer Visibility", ge=0, le=1, allow_inf_nan=False, description="Sets the visibility of CodeFormer, values should be between 0 and 1.")
    codeformer_weight: float = Field(default=0, title="CodeFormer Weight", ge=0, le=1, allow_inf_nan=False, description="Sets the weight of CodeFormer, values should be between 0 and 1.")
    upscaling_resize: float = Field(default=2, title="Upscaling Factor", gt=0, description="By how much to upscale the image, only used when resize_mode=0.")
    upscaling_resize_w: int = Field(default=512, title="Target Width", ge=1, description="Target width for the upscaler to hit. Only used when resize_mode=1.")
    upscaling_resize_h: int = Field(default=512, title="Target Height", ge=1, description="Target height for the upscaler to hit. Only used when resize_mode=1.")
    upscaling_crop: bool = Field(default=True, title="Crop to fit", description="Should the upscaler crop the image to fit in the chosen size?")
    upscaler_1: str = Field(default="None", title="Main upscaler", description=f"The name of the main upscaler to use, it has to be one of this list: {' , '.join([x.name for x in sd_upscalers])}")
    upscaler_2: str = Field(default="None", title="Secondary upscaler", description=f"The name of the secondary upscaler to use, it has to be one of this list: {' , '.join([x.name for x in sd_upscalers])}")
    extras_upscaler_2_visibility: float = Field(default=0, title="Secondary upscaler visibility", ge=0, le=1, allow_inf_nan=False, description="Sets the visibility of secondary upscaler, values should be between 0 and 1.")
    upscale_first: bool = Field(default=False, title="Upscale first", description="Should the upscaler run before restoring faces?")

class ExtraBaseResponse(BaseModel):
    html_info: str = Field(title="HTML info", description="A series of HTML tags containing the process info.")

class ExtrasSingleImageRequest(ExtrasBaseRequest):
    image: str = Field(default="", title="Image", description="Image to work on, must be a Base64 string containing the image's data.")

class ExtrasSingleImageResponse(ExtraBaseResponse):
    image: Optional[str] = Field(default=None, title="Image", description="The generated image in base64 format.")

class FileData(BaseModel):
    data: str = Field(title="File data", description="Base64 representation of the file")
    name: str = Field(title="File name")

class ExtrasBatchImagesRequest(ExtrasBaseRequest):
    imageList: list[FileData] = Field(title="Images", description="List of images to work on. Must be Base64 strings")

class ExtrasBatchImagesResponse(ExtraBaseResponse):
    images: list[str] = Field(title="Images", description="The generated images in base64 format.")

class PNGInfoRequest(BaseModel):
    image: str = Field(title="Image", description="The base64 encoded PNG image")

class PNGInfoResponse(BaseModel):
    info: str = Field(title="Image info", description="A string with the parameters used to generate the image")
    items: dict = Field(title="Items", description="A dictionary containing all the other fields the image had")
    parameters: dict = Field(title="Parameters", description="A dictionary with parsed generation info fields")

class ProgressRequest(BaseModel):
    skip_current_image: bool = Field(default=False, title="Skip current image", description="Skip current image serialization")

class ProgressResponse(BaseModel):
    progress: float = Field(title="Progress", description="The progress with a range of 0 to 1")
    eta_relative: float = Field(title="ETA in secs")
    state: dict = Field(title="State", description="The current state snapshot")
    current_image: Optional[str] = Field(default=None, title="Current image", description="The current image in base64 format. opts.show_progress_every_n_steps is required for this to work.")
    textinfo: Optional[str] = Field(default=None, title="Info text", description="Info text used by WebUI.")

class InterrogateRequest(BaseModel):
    image: str = Field(default="", title="Image", description="Image to work on, must be a Base64 string containing the image's data.")
    model: str = Field(default="clip", title="Model", description="The interrogate model used.")

class InterrogateResponse(BaseModel):
    caption: Optional[str] = Field(default=None, title="Caption", description="The generated caption for the image.")

class TrainResponse(BaseModel):
    info: str = Field(title="Train info", description="Response string from train embedding task.")

class CreateResponse(BaseModel):
    info: str = Field(title="Create info", description="Response string from create embedding task.")

fields = {}
for key, metadata in opts.data_labels.items():
    value = opts.data.get(key)
    optType = opts.typemap.get(type(metadata.default), type(metadata.default)) if metadata.default is not None else Any
    optType = NumberAsStr if optType is str else optType

    if metadata is not None:
        fields.update({key: (Optional[optType], Field(default=metadata.default, description=metadata.label))})
    else:
        fields.update({key: (Optional[optType], Field(default=None))})

OptionsModel = create_model("Options", **fields)


def options_response_model():
    # The integrated extension registers its setting after this module is imported.
    # Only opt this public field into the API, not arbitrary extension settings.
    key = "control_net_model_cache_size"
    if key in OptionsModel.model_fields or key not in opts.data_labels:
        return OptionsModel
    info = opts.data_labels[key]
    return create_model("OptionsWithControlNet", __base__=OptionsModel,
                        control_net_model_cache_size=(int, Field(default=info.default, ge=0, le=10, description=info.label)))


def _flag_field_type(flag):
    enum_type = flag.type if isinstance(flag.type, type) and issubclass(flag.type, enum.Enum) else getattr(flag, "_enum", None)
    if not (isinstance(enum_type, type) and issubclass(enum_type, enum.Enum)):
        enum_type = type(flag.default) if isinstance(flag.default, enum.Enum) else None
    is_path = flag.type in (Path, normalized_filepath) or isinstance(flag.default, Path)
    is_list = (
        flag.nargs not in (None, '?', 0)
        or isinstance(flag, (argparse._ExtendAction, argparse._AppendAction))
        or isinstance(flag.default, list)
    )
    if is_list:
        if enum_type is not None:
            item_t = Union[NumberAsStr, enum_type]
        elif is_path:
            item_t = Union[NumberAsStr, Path]
        else:
            item_t = NumberAsStr
        return Optional[Union[list[item_t], item_t]]
    if is_path:
        return Optional[Union[NumberAsStr, Path]]
    if enum_type is not None:
        return Optional[Union[NumberAsStr, enum_type]]
    if flag.default is not None:
        _type = type(flag.default)
        return NumberAsStr if _type is str else _type
    return Optional[NumberAsStr]


def _build_flags_model(arg_parser):
    flags = {}
    for flag in vars(arg_parser)['_option_string_actions'].values():
        if flag.dest != 'help':
            default = copy.deepcopy(flag.default) if isinstance(flag.default, (dict, list, set)) else flag.default
            flags[flag.dest] = (_flag_field_type(flag), Field(default=default, description=flag.help))
    return create_model("Flags", **flags)


FlagsModel = _build_flags_model(parser)

class SamplerItem(BaseModel):
    name: str = Field(title="Name")
    aliases: list[str] = Field(title="Aliases")
    options: dict[str, NumberAsStr] = Field(title="Options")

class SchedulerItem(BaseModel):
    name: str = Field(title="Name")
    label: str = Field(title="Label")
    aliases: Optional[list[str]] = Field(default=None, title="Aliases")
    default_rho: Optional[float] = Field(default=None, title="Default Rho")
    need_inner_model: Optional[bool] = Field(default=None, title="Needs Inner Model")

class UpscalerItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str = Field(title="Name")
    model_name: Optional[str] = Field(default=None, title="Model Name")
    model_path: Optional[str] = Field(default=None, title="Path")
    model_url: Optional[str] = Field(default=None, title="URL")
    scale: Optional[float] = Field(default=None, title="Scale")

class LatentUpscalerModeItem(BaseModel):
    name: str = Field(title="Name")

class SDModelItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    title: str = Field(title="Title")
    model_name: str = Field(title="Model Name")
    hash: Optional[str] = Field(default=None, title="Short hash")
    sha256: Optional[str] = Field(default=None, title="sha256 hash")
    filename: str = Field(title="Filename")
    config: Optional[str] = Field(default=None, title="Config file")

class SDVaeItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str = Field(title="Model Name")
    filename: str = Field(title="Filename")

class FaceRestorerItem(BaseModel):
    name: str = Field(title="Name")
    cmd_dir: Optional[str] = Field(default=None, title="Path")

class RealesrganItem(BaseModel):
    name: str = Field(title="Name")
    path: Optional[str] = Field(default=None, title="Path")
    scale: Optional[int] = Field(default=None, title="Scale")

class PromptStyleItem(BaseModel):
    name: str = Field(title="Name")
    prompt: Optional[str] = Field(default=None, title="Prompt")
    negative_prompt: Optional[str] = Field(default=None, title="Negative Prompt")


class EmbeddingItem(BaseModel):
    step: Optional[int] = Field(default=None, title="Step", description="The number of steps that were used to train this embedding, if available")
    sd_checkpoint: Optional[str] = Field(default=None, title="SD Checkpoint", description="The hash of the checkpoint this embedding was trained on, if available")
    sd_checkpoint_name: Optional[str] = Field(default=None, title="SD Checkpoint Name", description="The name of the checkpoint this embedding was trained on, if available. Note that this is the name that was used by the trainer; for a stable identifier, use `sd_checkpoint` instead")
    shape: int = Field(title="Shape", description="The length of each individual vector in the embedding")
    vectors: int = Field(title="Vectors", description="The number of vectors in the embedding")

class EmbeddingsResponse(BaseModel):
    loaded: dict[str, EmbeddingItem] = Field(title="Loaded", description="Embeddings loaded for the current model")
    skipped: dict[str, EmbeddingItem] = Field(title="Skipped", description="Embeddings skipped for the current model (likely due to architecture incompatibility)")

class MemoryResponse(BaseModel):
    ram: dict = Field(title="RAM", description="System memory stats")
    cuda: dict = Field(title="CUDA", description="nVidia CUDA memory stats")


class ScriptsList(BaseModel):
    txt2img: Optional[list] = Field(default=None, title="Txt2img", description="Titles of scripts (txt2img)")
    img2img: Optional[list] = Field(default=None, title="Img2img", description="Titles of scripts (img2img)")


class ScriptArg(BaseModel):
    label: Optional[str] = Field(default=None, title="Label", description="Name of the argument in UI")
    value: Optional[Any] = Field(default=None, title="Value", description="Default value of the argument")
    minimum: Optional[Any] = Field(default=None, title="Minimum", description="Minimum allowed value for the argumentin UI")
    maximum: Optional[Any] = Field(default=None, title="Minimum", description="Maximum allowed value for the argumentin UI")
    step: Optional[Any] = Field(default=None, title="Minimum", description="Step for changing value of the argumentin UI")
    choices: Optional[list[str]] = Field(default=None, title="Choices", description="Possible values for the argument")


class ScriptInfo(BaseModel):
    name: Optional[str] = Field(default=None, title="Name", description="Script name")
    is_alwayson: Optional[bool] = Field(default=None, title="IsAlwayson", description="Flag specifying whether this script is an alwayson script")
    is_img2img: Optional[bool] = Field(default=None, title="IsImg2img", description="Flag specifying whether this script is an img2img script")
    args: list[ScriptArg] = Field(title="Arguments", description="List of script's arguments")

class ExtensionItem(BaseModel):
    name: str = Field(title="Name", description="Extension name")
    remote: str = Field(title="Remote", description="Extension Repository URL")
    branch: Optional[str] = Field(default=None, title="Branch", description="Extension Repository Branch")
    commit_hash: str = Field(title="Commit Hash", description="Extension Repository Commit Hash")
    version: str = Field(title="Version", description="Extension Version")
    commit_date: str = Field(title="Commit Date", description="Extension Repository Commit Date")
    enabled: bool = Field(title="Enabled", description="Flag specifying whether this extension is enabled")
