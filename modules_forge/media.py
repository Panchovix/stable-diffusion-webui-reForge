import dataclasses
import io
import math
import os
import tempfile
import types
from fractions import Fraction

# frames per second when neither the request nor the family hints set one
FPS = 24.0
BT709_NCL = 1
LAYOUTS = {1: 'mono', 2: 'stereo', 6: '5.1'}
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


def mime(result):
    return 'audio/flac' if result.kind == 'audio' else 'video/mp4'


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


def mp4(result, file, infotext=None):
    import av
    import numpy

    # VideoFromComponents.save_to of the pin with the CreateVideo and SaveVideo defaults: h264 at crf 18 in 8-bit yuv420p, sRGB, aac
    options = {'movflags': 'use_metadata_tags+faststart' if isinstance(file, str) else 'use_metadata_tags'}
    with av.open(file, mode='w', format='mp4', options=options) as output:
        if infotext:
            output.metadata['comment'] = infotext
        frames = result.frames
        frame_rate = Fraction(round(Fraction(float(result.fps)) * 1000), 1000)
        video = output.add_stream('h264', rate=frame_rate)
        video.width, video.height = frames.shape[2], frames.shape[1]
        video.pix_fmt = 'yuv420p'
        video.options = {'crf': '18'}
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
    starts = numpy.arange(width) * mono.size // width
    rows = [numpy.rint((1 - numpy.clip(x, -1, 1)) * (height - 1) / 2).astype(int) for x in (numpy.maximum.reduceat(mono, starts), numpy.minimum.reduceat(mono, starts))]
    draw = ImageDraw.Draw(image)
    for x, (top, bottom) in enumerate(zip(*rows)):
        draw.line([(x, int(top)), (x, int(bottom))], fill=WAVEFORM_COLOR)
    return image


def encode(result):
    buffer = io.BytesIO()
    (flac if result.kind == 'audio' else mp4)(result, buffer, result.infotext)
    return buffer.getvalue()


def extension(result):
    return '.flac' if result.kind == 'audio' else '.mp4'


def save(result, path):
    (flac if result.kind == 'audio' else mp4)(result, path, result.infotext)
    result.path = path
    return path


def temp_file(result):
    from modules import shared

    folder = shared.opts.temp_dir or os.environ.get('GRADIO_TEMP_DIR') or tempfile.gettempdir()
    os.makedirs(folder, exist_ok=True)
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
    alphas = []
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
            if frame.pts < 0:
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
    if not parts:
        raise ValueError("No audio frames decoded.")
    wav = torch.cat(parts, dim=1)
    if wav.dtype.is_floating_point:
        return wav, rate
    if wav.dtype in (torch.int16, torch.int32):
        return wav.float() / (2 ** (15 if wav.dtype == torch.int16 else 31)), rate
    raise ValueError(f"Unsupported wav dtype: {wav.dtype}")
