import dataclasses
import io
import logging
import math
import os
import shutil
import tempfile
import types
from fractions import Fraction
from functools import partial

logger = logging.getLogger(__name__)

# frames per second when neither the request nor the family hints set one
FPS = 24.0
BT709_NCL = 1
LAYOUTS = {1: 'mono', 2: 'stereo', 6: '5.1'}
AUDIO_MIMES = {'flac': 'audio/flac', 'wav': 'audio/wav', 'mp3': 'audio/mpeg'}
EIGHT_BIT = ('yuvj420p', 'yuvj422p', 'yuvj444p', 'rgb24', 'rgba', 'pal8')
FLOAT_PLANES = ('gbrpf16le', 'gbrpf16be', 'gbrapf16le', 'gbrapf16be', 'grayf16le', 'grayf16be', 'gbrpf32le', 'gbrpf32be', 'gbrapf32le', 'gbrapf32be', 'grayf32le', 'grayf32be')
# the waveform image a sample of an audio model shows in the gallery: width, height, background and line
WAVEFORM_SIZE = (1024, 256)
WAVEFORM_BACKGROUND = (24, 24, 24)
WAVEFORM_COLOR = (90, 180, 255)
# files of the last generation from the UI, for the video and audio outputs under the gallery
latest = types.SimpleNamespace(key=None, files=[])


@dataclasses.dataclass
class MediaResult:
    kind: str
    frames: object = None
    fps: float = None
    audio: object = None
    sample_rate: int = None
    infotext: str = None
    path: str = None
    container: str = None


VIDEO_MIMES = {"mp4": "video/mp4", "mkv": "video/x-matroska"}
VIDEO_CONTAINERS = tuple(VIDEO_MIMES)
VIDEO_PRESETS = ("Automatic", "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")
VIDEO_PROFILES = ("Automatic", "baseline", "main", "high")


def video_container(result=None):
    from modules import shared

    # API responses may be encoded after the request's overrides are restored.
    selected = getattr(result, "container", None) or getattr(shared.opts, "video_container", "mp4")
    return selected if selected in VIDEO_CONTAINERS else "mp4"


def video_codec():
    from modules import shared

    return 'h265' if getattr(shared.opts, 'video_codec', 'h264') == 'h265' else 'h264'


def video_crf():
    from modules import shared

    try:
        return max(0, min(51, int(getattr(shared.opts, 'video_crf', 18))))
    except (TypeError, ValueError):
        return 18


def audio_format():
    from modules import shared

    fmt = getattr(shared.opts, 'audio_format', 'flac')
    return fmt if fmt in ('wav', 'mp3', 'flac') else 'flac'


def _pick_encoder(*names):
    import av

    available = getattr(av.codec, 'codecs_available', None)
    for name in names:
        if available is not None and name not in available:
            continue
        try:
            av.Codec(name, 'w')
            return name
        except Exception:
            continue
    return None


def _seek_pos(file):
    if not isinstance(file, (str, os.PathLike)) and hasattr(file, 'seek') and hasattr(file, 'tell'):
        return file.tell()
    return None


def _reset_buffer(file, pos):
    if pos is not None:
        file.seek(pos)
        if hasattr(file, 'truncate'):
            file.truncate(pos)


def mime(result):
    if result.kind == "audio":
        return AUDIO_MIMES[audio_writer()[0]]
    ext = os.path.splitext(result.path)[1].lower()[1:] if result.path else ""
    return VIDEO_MIMES[ext if ext in VIDEO_MIMES else video_container(result)]


def color(target):
    from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc

    target.color_primaries = ColorPrimaries.BT709
    target.color_trc = ColorTrc.IEC61966_2_1
    target.colorspace = BT709_NCL
    target.color_range = ColorRange.MPEG


def pcm(audio):
    import numpy

    # waveform.float().cpu().contiguous().numpy() of the pin: the audio VAE gives tensors in the model dtype and device
    if isinstance(audio, numpy.ndarray):
        return numpy.ascontiguousarray(audio, dtype=numpy.float32)
    return audio.float().cpu().contiguous().numpy()


def _write_video(result, file, infotext, codec_name, crf, *, muxer):
    import av
    import numpy

    # VideoFromComponents.save_to of the pin with the CreateVideo and SaveVideo defaults: 8-bit yuv420p, sRGB, aac
    options = {}
    if muxer == 'mp4':
        options['movflags'] = 'use_metadata_tags+faststart' if isinstance(file, (str, os.PathLike)) else 'use_metadata_tags'
    with av.open(file, mode='w', format=muxer, options=options) as output:
        if infotext:
            output.metadata['comment'] = infotext
        frames = result.frames
        frame_rate = Fraction(round(Fraction(float(result.fps)) * 1000), 1000)
        video = output.add_stream(codec_name, rate=frame_rate)
        video.width, video.height = frames.shape[2], frames.shape[1]
        video.pix_fmt = 'yuv420p'
        if muxer == 'mp4' and codec_name in ('hevc', 'libx265'):
            try:
                video.codec_tag = 'hvc1'
            except Exception:
                pass
        from modules import shared

        options = {'crf': str(crf)}
        preset = getattr(shared.opts, "video_preset", "Automatic")
        encoder = video.codec_context.name
        if preset in VIDEO_PRESETS[1:] and encoder in ("libx264", "libx265"):
            options["preset"] = preset
        profile = getattr(shared.opts, "video_profile", "Automatic")
        if encoder == "libx264" and crf > 0 and video_codec() == "h264" and profile in VIDEO_PROFILES[1:]:
            options["profile"] = profile
            # x264 profiles constrain tools. ultrafast disables the tools that signal Main and High.
            if preset == "ultrafast" and profile == "main":
                options["coder"] = "cabac"
            elif preset == "ultrafast" and profile == "high":
                options["8x8dct"] = "1"
        video.options = options
        color(video.codec_context)
        audio = None
        if result.audio is not None:
            rate = int(result.sample_rate)
            waveform = pcm(result.audio[:, :math.ceil((rate / frame_rate) * frames.shape[0])])
            layout = LAYOUTS.get(waveform.shape[0], 'stereo')
            audio = output.add_stream('aac', rate=rate, layout=layout)
        for frame in frames:
            frame = av.VideoFrame.from_ndarray(numpy.asarray(frame), format='rgb24').reformat(format='yuv420p', dst_colorspace=BT709_NCL)
            color(frame)
            output.mux(video.encode(frame))
        output.mux(video.encode(None))
        if audio is not None:
            frame = av.AudioFrame.from_ndarray(numpy.ascontiguousarray(waveform), format='fltp', layout=layout)
            frame.sample_rate = rate
            frame.pts = 0
            output.mux(audio.encode(frame))
            output.mux(audio.encode(None))


_write_mp4 = partial(_write_video, muxer="mp4")
_write_mkv = partial(_write_video, muxer="matroska")


def _encode_video(result, file, infotext, writer):
    crf = video_crf()
    if video_codec() == 'h265':
        hevc = _pick_encoder('hevc', 'libx265')
        if hevc is None:
            logger.warning("H.265/HEVC encoder unavailable; falling back to h264.")
        else:
            pos = _seek_pos(file)
            try:
                writer(result, file, infotext, hevc, crf)
                return
            except Exception as err:
                logger.warning("H.265/HEVC encoding failed (%s); falling back to h264.", err)
                _reset_buffer(file, pos)
    writer(result, file, infotext, 'h264', crf)


def mp4(result, file, infotext=None):
    _encode_video(result, file, infotext, _write_mp4)


def mkv(result, file, infotext=None):
    _encode_video(result, file, infotext, _write_mkv)


def video_writer(result):
    container = video_container(result)
    return container, mkv if container == 'mkv' else mp4


def flac(result, file, infotext=None):
    import av
    import numpy

    # AudioSaveHelper.save_audio of the pin in flac
    waveform = pcm(result.audio)
    layout = 'mono' if waveform.shape[0] == 1 else 'stereo'
    with av.open(file, mode='w', format='flac') as output:
        if infotext:
            output.metadata['comment'] = infotext
        stream = output.add_stream('flac', rate=int(result.sample_rate), layout=layout)
        frame = av.AudioFrame.from_ndarray(numpy.ascontiguousarray(waveform.T).reshape(1, -1), format='flt', layout=layout)
        frame.sample_rate = int(result.sample_rate)
        frame.pts = 0
        output.mux(stream.encode(frame))
        output.mux(stream.encode(None))


def wav(result, file, infotext=None):
    import av
    import numpy

    waveform = pcm(result.audio)
    layout = 'mono' if waveform.shape[0] == 1 else 'stereo'
    rate = int(result.sample_rate)
    clipped = numpy.clip(waveform, -1.0, 1.0)
    samples = numpy.ascontiguousarray((clipped * 32767.0).round().astype(numpy.int16).T).reshape(1, -1)
    with av.open(file, mode='w', format='wav') as output:
        if infotext:
            output.metadata['comment'] = infotext
        stream = output.add_stream('pcm_s16le', rate=rate, layout=layout)
        frame = av.AudioFrame.from_ndarray(samples, format='s16', layout=layout)
        frame.sample_rate = rate
        frame.pts = 0
        output.mux(stream.encode(frame))
        output.mux(stream.encode(None))


def _write_mp3(result, file, infotext=None):
    import av
    import numpy

    codec_name = _pick_encoder('libmp3lame', 'mp3')
    if codec_name is None:
        raise RuntimeError("MP3 encoder is unavailable")
    waveform = pcm(result.audio)
    layout = 'mono' if waveform.shape[0] == 1 else 'stereo'
    rate = int(result.sample_rate)
    with av.open(file, mode='w', format='mp3') as output:
        if infotext:
            output.metadata['comment'] = infotext
        stream = output.add_stream(codec_name, rate=rate, layout=layout)
        frame = av.AudioFrame.from_ndarray(numpy.ascontiguousarray(waveform, dtype=numpy.float32), format='fltp', layout=layout)
        frame.sample_rate = rate
        frame.pts = 0
        output.mux(stream.encode(frame))
        output.mux(stream.encode(None))


def mp3(result, file, infotext=None):
    pos = _seek_pos(file)
    try:
        _write_mp3(result, file, infotext)
        return 'mp3'
    except Exception as err:
        logger.warning("MP3 encoding failed (%s); falling back to flac.", err)
        _reset_buffer(file, pos)
        flac(result, file, infotext)
        return 'flac'


def audio_writer(fmt=None):
    chosen = audio_format() if fmt is None else fmt
    if chosen == 'wav':
        return ('wav', wav)
    if chosen == 'mp3':
        if _pick_encoder('libmp3lame', 'mp3') is not None:
            return ('mp3', mp3)
        logger.warning("MP3 encoder unavailable; falling back to flac.")
        return ('flac', flac)
    return ('flac', flac)


def waveform_image(audio):
    import numpy
    from PIL import Image, ImageDraw

    # the min and max of the channel mean over the samples of each column, from +1 at the top to -1 at the bottom,
    # drawn without antialiasing: the same audio gives the same bytes
    width, height = WAVEFORM_SIZE
    image = Image.new('RGB', WAVEFORM_SIZE, WAVEFORM_BACKGROUND)
    waveform = pcm(audio)
    if waveform.size == 0:
        return image
    mono = numpy.nan_to_num(waveform.reshape(-1, waveform.shape[-1]).mean(axis=0))
    starts = (numpy.arange(width, dtype=numpy.int64) * mono.size // width).astype(numpy.intp, copy=False)
    rows = [numpy.rint((1 - numpy.clip(x, -1, 1)) * (height - 1) / 2).astype(int) for x in (numpy.maximum.reduceat(mono, starts), numpy.minimum.reduceat(mono, starts))]
    draw = ImageDraw.Draw(image)
    for x, (top, bottom) in enumerate(zip(*rows)):
        draw.line([(x, int(top)), (x, int(bottom))], fill=WAVEFORM_COLOR)
    return image


def encode(result):
    buffer = io.BytesIO()
    _, writer = audio_writer() if result.kind == 'audio' else video_writer(result)
    writer(result, buffer, result.infotext)
    return buffer.getvalue()


def extension(result):
    return f'.{audio_writer()[0]}' if result.kind == 'audio' else f'.{video_container(result)}'


def _remove_frames(folder):
    try:
        shutil.rmtree(folder)
    except OSError as err:
        logger.warning("Could not remove incomplete video frames in '%s': %s", folder, err)


def _save_video_frames(frames, video_path):
    import numpy
    from PIL import Image
    from modules import model_dirs

    parent = os.path.dirname(video_path) or '.'
    parent = model_dirs.validate_output_dir(parent, label="video frames").normalized
    count, height, width, channels = frames.shape
    raw_bytes = height * (width * channels + 1)
    # Allow for PNG scanlines, worst-case compression overhead and filesystem allocation.
    # Leave a raw-video-sized allowance for the subsequent video write.
    required = count * (2 * raw_bytes + raw_bytes // 100 + 8192)
    free = shutil.disk_usage(parent).free
    if free < required:
        raise OSError(f"need about {required:,} bytes, only {free:,} bytes available")

    stem = os.path.splitext(os.path.basename(video_path))[0]
    stem_limit = max(0, model_dirs.safe_statvfs_namemax(parent) - 32)
    while len(os.fsencode(stem)) > stem_limit:
        stem = stem[:-1]
    folder = tempfile.mkdtemp(prefix=f'{stem}.frames-', dir=parent)
    digits = max(5, len(str(count - 1)))
    try:
        for i, frame in enumerate(frames):
            with open(os.path.join(folder, f'{i:0{digits}d}.png'), 'xb') as file:
                Image.fromarray(numpy.asarray(frame)).save(file, format='PNG', compress_level=1)
    except BaseException:
        _remove_frames(folder)
        raise
    return folder


def save(result, path, *, sample=False):
    stem, _ = os.path.splitext(path)
    if result.kind == 'audio':
        fmt, writer = audio_writer()
        target = f'{stem}.{fmt}'
        actual = writer(result, target, result.infotext)
        if isinstance(actual, str) and actual != fmt:
            actual_path = f'{stem}.{actual}'
            if os.path.exists(target) and target != actual_path:
                os.replace(target, actual_path)
            target = actual_path
        result.path = target
        return target
    container, writer = video_writer(result)
    actual_path = f"{stem}.{container}"
    frames_folder = None
    if sample:
        from modules import shared

        if getattr(shared.opts, 'video_save_frames', False):
            try:
                frames_folder = _save_video_frames(result.frames, actual_path)
            except (OSError, ValueError) as err:
                logger.warning("Could not export video frames for '%s': %s", actual_path, err)
    try:
        writer(result, actual_path, result.infotext)
    except BaseException:
        if frames_folder is not None:
            _remove_frames(frames_folder)
        raise
    result.path = actual_path
    return actual_path


def _truncate_stem(path, filename, ext_len):
    fullfn_without_extension = os.path.join(path, filename)
    if hasattr(os, 'statvfs'):
        from modules import model_dirs

        max_name_len = model_dirs.safe_statvfs_namemax(path, default=255)
        limit = max_name_len - max(4, ext_len)
        if len(path) + 1 < limit:
            return fullfn_without_extension[:limit]
        return os.path.join(path, filename[:max(1, limit)])
    return fullfn_without_extension


def next_sample_stem(p, image, seed, prompt, ext=''):
    from modules import images, model_dirs, shared

    opts = shared.opts
    path = getattr(p, 'outpath_samples', None) or opts.outdir_samples or opts.outdir_txt2img_samples
    namegen = images.FilenameGenerator(p, seed, prompt, image, basename="")
    if opts.save_to_dirs:
        dirname = namegen.apply(opts.directories_filename_pattern or "[prompt_words]").lstrip(' ').rstrip('\\ /')
        path = os.path.join(path, dirname)
    path = model_dirs.validate_output_dir(path, label="media output", create=True).normalized

    if seed is None:
        file_decoration = ""
    elif opts.save_to_dirs:
        file_decoration = opts.samples_filename_pattern or "[seed]"
    else:
        file_decoration = opts.samples_filename_pattern or "[seed]-[prompt_spaces]"

    file_decoration = namegen.apply(file_decoration)
    add_number = opts.save_images_add_number or file_decoration == ''
    if file_decoration != "" and add_number:
        file_decoration = f"-{file_decoration}"

    ext_norm = (f'.{ext}' if ext and not ext.startswith('.') else ext) or ''
    exts = tuple(dict.fromkeys(e for e in ('.png', '.mp4', '.mkv', '.flac', '.wav', '.mp3', ext_norm) if e))
    ext_len = max(4, len(ext_norm)) if ext_norm else max(4, *(len(e) for e in exts))

    if add_number:
        basecount = images.get_next_sequence_number(path, "")
        stem = None
        for i in range(500):
            fn = f"{basecount + i:05}"
            stem = _truncate_stem(path, f"{fn}{file_decoration}", ext_len)
            if not any(os.path.exists(f"{stem}{e}") for e in exts):
                break
        return stem
    return _truncate_stem(path, file_decoration, ext_len)


def temp_file(result):
    from modules import model_dirs, shared

    folder = shared.opts.temp_dir or os.environ.get('GRADIO_TEMP_DIR') or tempfile.gettempdir()
    folder = model_dirs.validate_output_dir(folder, label="media temp", create=True).normalized
    with tempfile.NamedTemporaryFile(dir=folder, suffix=extension(result), delete=False) as file:
        return file.name


def remember(p, processed):
    if not getattr(p, 'is_api', False) and not getattr(p, 'own_media', False):
        latest.key = (processed.job_timestamp, list(processed.infotexts))
        latest.files = [(result.kind, result.path) for result in processed.media if result.path is not None]


def recall(job_timestamp, infotexts):
    return latest.files if latest.key == (job_timestamp, infotexts) else []


class Orientation:
    # _FrameOrientationReader of the pin: rotation and mirroring from the display matrix of each frame
    def __init__(self):
        import av

        self.graph = av.filter.Graph()
        self.encoder = None
        self.reformatter = None

    def read(self, frame):
        import struct
        import av
        from av.video.reformatter import VideoReformatter

        if not self.graph.configured:
            self.graph.threads = 1
            self.graph.link_nodes(self.graph.add_buffer(template=frame), self.graph.add("sidedata", "mode=select:type=DISPLAYMATRIX"), self.graph.add("buffersink"))
            self.graph.configure()
        self.graph.push(frame)
        try:
            sample = self.graph.pull()
        except av.error.BlockingIOError:
            return 0, False
        if self.encoder is None:
            self.encoder = av.CodecContext.create("tiff", "w")
            self.encoder.width = self.encoder.height = 1
            self.encoder.pix_fmt = "gray"
            self.encoder.time_base = frame.time_base
            self.encoder.thread_count = 1
            self.reformatter = VideoReformatter()
        sample = self.reformatter.reformat(sample, 1, 1, "gray", interpolation="POINT", threads=1)
        packet, = self.encoder.encode(sample)
        data = memoryview(packet)
        directory, = struct.unpack_from("<I", data, 4)
        count, = struct.unpack_from("<H", data, directory)
        start = directory + 2
        for tag, value in struct.iter_unpack("<H6xH2x", data[start:start + 12 * count]):
            if tag == 274:
                return int(round(frame.rotation // 90)) % 4 if frame.rotation else 0, value in (2, 4, 5, 7)
        return 0, False


def read_video(file, with_alpha=False):
    import av
    import numpy
    import torch

    # VideoFromFile.get_components of the pin without trim or crop: frames float32 [N, H, W, 3] in 0..1 and the frame rate,
    # with_alpha adds its alpha [N, H, W, 1], None for a file without alpha
    av_err_cls = getattr(av, "AVError", None) or getattr(getattr(av, "error", None), "FFmpegError", None)
    catch_errs = (av_err_cls, OSError) if isinstance(av_err_cls, type) and issubclass(av_err_cls, BaseException) else (OSError,)
    alphas = []
    try:
        with av.open(file, mode='r') as container:
            if not container.streams.video:
                raise ValueError("No video stream found in the file.")
            stream = container.streams.video[0]
            stream.thread_type = 'AUTO'
            orientation, image_format, align, frames = Orientation(), None, None, []
            apng, turn = container.format.name == 'apng', None
            for frame in container.decode(stream):
                if turn is None or not apng:
                    turn = orientation.read(frame)
                if frame.pts is not None and frame.pts < 0:
                    continue
                if image_format is None:
                    alpha = frame.format.name == 'pal8' or any(c.is_alpha for c in frame.format.components)
                    if frame.format.name in EIGHT_BIT:
                        image_format = 'rgba' if alpha else 'rgb24'
                    else:
                        image_format = 'gbrapf32le' if alpha else 'gbrpf32le'
                if frame.format.name in FLOAT_PLANES:
                    dtype = numpy.dtype(f"{'>' if frame.format.is_big_endian else '<'}f{frame.format.components[0].bits // 8}")
                    planes = [numpy.ndarray((frame.height, frame.width), dtype=dtype, buffer=frame.planes[c.plane], strides=(frame.planes[c.plane].line_size, dtype.itemsize))
                              for c in frame.format.components]
                    img = numpy.stack(planes * 3 if len(planes) == 1 else planes, axis=-1, dtype=numpy.float32)
                elif image_format in ('gbrpf32le', 'gbrapf32le') and frame.width % 32 != 0:
                    # the pin pads to a multiple of 32 and smears the border: the decode of other widths is not deterministic
                    if align is None:
                        pad_w, pad_h = ((frame.width + 31) // 32) * 32, ((frame.height + 31) // 32) * 32
                        graph = av.filter.Graph()
                        source = graph.add_buffer(width=frame.width, height=frame.height, format=frame.format.name, time_base=stream.time_base)
                        pad = graph.add('pad', f'{pad_w}:{pad_h}:0:0')
                        fill = graph.add('fillborders', f'left=0:right={pad_w - frame.width}:top=0:bottom={pad_h - frame.height}:mode=smear')
                        sink = graph.add('buffersink')
                        source.link_to(pad)
                        pad.link_to(fill)
                        fill.link_to(sink)
                        graph.configure()
                        align = (graph, source, sink)
                    align[1].push(frame)
                    img = numpy.ascontiguousarray(align[2].pull().to_ndarray(format=image_format)[:frame.height, :frame.width])
                else:
                    img = frame.to_ndarray(format=image_format)
                rotation, mirrored = turn
                if mirrored:
                    img = img[::-1]
                if rotation or mirrored:
                    img = numpy.rot90(img, k=rotation).copy()
                frames.append(img[..., :3])
                if with_alpha and alpha:
                    alphas.append(img[..., -1:])
            fps = Fraction(stream.average_rate) if stream.average_rate else Fraction(1)
    except catch_errs as exc:
        raise ValueError(f"Failed to decode video: {exc}") from exc
    if not frames:
        return (torch.zeros(0, 0, 0, 3), fps) + ((None,) if with_alpha else ())
    images = torch.from_numpy(numpy.stack(frames))
    images = torch.div(images, 255.0) if images.dtype == torch.uint8 else images
    if not with_alpha:
        return images, fps
    planes = torch.from_numpy(numpy.stack(alphas)) if alphas else None
    return images, fps, (torch.div(planes, 255.0) if planes is not None and planes.dtype == torch.uint8 else planes)


def read_audio(file):
    import av
    import torch

    # load of nodes_audio.py in the pin (LoadAudio): float32 [channels, samples] and the sample rate
    av_err_cls = getattr(av, "AVError", None) or getattr(getattr(av, "error", None), "FFmpegError", None)
    catch_errs = (av_err_cls, OSError) if isinstance(av_err_cls, type) and issubclass(av_err_cls, BaseException) else (OSError,)
    try:
        with av.open(file) as container:
            if not container.streams.audio:
                raise ValueError("No audio stream found in the file.")
            stream = container.streams.audio[0]
            rate, channels, parts = stream.codec_context.sample_rate, stream.channels, []
            for frame in container.decode(streams=stream.index):
                buf = torch.from_numpy(frame.to_ndarray())
                if buf.shape[0] != channels:
                    buf = buf.view(-1, channels).t()
                parts.append(buf)
    except catch_errs as exc:
        raise ValueError(f"Failed to decode audio: {exc}") from exc
    if not parts:
        raise ValueError("No audio frames decoded.")
    wav = torch.cat(parts, dim=1)
    if wav.dtype.is_floating_point:
        return wav, rate
    if wav.dtype in (torch.int16, torch.int32):
        return wav.float() / (2 ** (15 if wav.dtype == torch.int16 else 31)), rate
    raise ValueError(f"Unsupported wav dtype: {wav.dtype}")
