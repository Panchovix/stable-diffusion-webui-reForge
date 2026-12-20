"""Neo-compatible Spectrum preset lists, stored separately for each data directory."""
import json
import os
from pathlib import Path
import tempfile
import threading

import gradio as gr

from lib_spectrum import parameters
from modules import paths_internal, shared

_lock = threading.RLock()


def path():
    return Path(paths_internal.data_path) / "spectrum-presets.json"


def read():
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object in spectrum-presets.json")
    return {k: parameters(v) for k, v in data.items()}


def choices():
    try:
        return sorted(read(), key=str.casefold)
    except (ValueError, OSError) as exc:
        print(f"Spectrum preset file unavailable: {exc}")
        return []


def load(name):
    try:
        return read()[name]
    except (KeyError, ValueError, OSError) as exc:
        raise gr.Error(f"Cannot load Spectrum preset: {exc}") from exc


def change(name, *values):
    if getattr(shared.cmd_opts, "freeze_settings", False):
        raise gr.Error("Settings are frozen.")
    name = (name or "").strip()
    if not name:
        raise gr.Error("Select a Spectrum preset or enter a name.")
    with _lock:
        try:
            data = read()
            if values:
                data[name] = parameters(values)
            else:
                del data[name]
            dest = path()
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                    f.close()
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
        except (OSError, KeyError, ValueError) as exc:
            raise gr.Error(f"Cannot update Spectrum presets: {exc}") from exc
        return gr.update(choices=sorted(data, key=str.casefold), value=name if values else None)
