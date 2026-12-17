import hashlib
import os.path
import sqlite3

from modules import shared
import modules.cache

dump_cache = modules.cache.dump_cache
cache = modules.cache.cache


def calculate_sha256(filename):
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(blksize), b""):
            hash_sha256.update(chunk)

    return hash_sha256.hexdigest()


def sha256_from_cache(filename, title, use_addnet_hash=False):
    try:
        hashes = cache("hashes-addnet") if use_addnet_hash else cache("hashes")
        ondisk_mtime = os.path.getmtime(filename)
        if title not in hashes:
            return None
        cached_entry = hashes[title]
    except (OSError, sqlite3.Error):
        return None

    if not isinstance(cached_entry, dict):
        return None

    cached_sha256 = cached_entry.get("sha256", None)
    cached_mtime = cached_entry.get("mtime", 0)

    if ondisk_mtime > cached_mtime or cached_sha256 is None:
        return None

    return cached_sha256


def sha256(filename, title, use_addnet_hash=False):
    try:
        hashes = cache("hashes-addnet") if use_addnet_hash else cache("hashes")
    except (OSError, sqlite3.Error):
        hashes = None

    sha256_value = sha256_from_cache(filename, title, use_addnet_hash)
    if sha256_value is not None:
        return sha256_value

    if shared.cmd_opts.no_hashing or getattr(shared.opts, 'no_hashing', False):
        return None

    print(f"Calculating sha256 for {filename}: ", end='')
    if use_addnet_hash:
        with open(filename, "rb") as file:
            sha256_value = addnet_hash_safetensors(file)
    else:
        sha256_value = calculate_sha256(filename)
    print(f"{sha256_value}")

    if hashes is not None:
        try:
            hashes[title] = {
                "mtime": os.path.getmtime(filename),
                "sha256": sha256_value,
            }
            dump_cache()
        except (OSError, sqlite3.Error):
            pass

    return sha256_value


def addnet_hash_safetensors(b):
    """kohya-ss hash for safetensors from https://github.com/kohya-ss/sd-scripts/blob/main/library/train_util.py"""
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    b.seek(0)
    header = b.read(8)
    n = int.from_bytes(header, "little")

    offset = n + 8
    b.seek(offset)
    for chunk in iter(lambda: b.read(blksize), b""):
        hash_sha256.update(chunk)

    return hash_sha256.hexdigest()

