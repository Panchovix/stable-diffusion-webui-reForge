import dataclasses

# frames per second when neither the request nor the family hints set one
FPS = 24.0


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
