"""Download and cache the MediaPipe Face Landmarker model."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_FILENAME = "face_landmarker.task"


def cache_dir() -> Path:
    """Where models are cached.

    ``$LIPSHAPE_CACHE`` if set, else ``$XDG_CACHE_HOME/lipshape``, else
    ``~/.cache/lipshape``. Outside the repo, so the model is never committed.
    """
    if env := os.environ.get("LIPSHAPE_CACHE"):
        return Path(env).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base).expanduser() / "lipshape"


def model_path(download: bool = True) -> Path:
    """Return the path to ``face_landmarker.task``, downloading it once if needed."""
    path = cache_dir() / MODEL_FILENAME
    if path.exists() and path.stat().st_size > 0:
        return path
    if not download:
        raise FileNotFoundError(f"{path} not found; run `lipshape download-model`")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary file first so an interrupted download never
    # leaves a broken model in the cache.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(MODEL_URL, timeout=60) as resp:
            shutil.copyfileobj(resp, out)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
