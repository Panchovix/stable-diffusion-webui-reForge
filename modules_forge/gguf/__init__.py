import os


def require(path):
    try:
        import gguf
    except ImportError as e:
        raise RuntimeError(f'{os.path.basename(path)}: loading a GGUF file needs the gguf package, install it with pip install gguf==0.19.0') from e
    return gguf
