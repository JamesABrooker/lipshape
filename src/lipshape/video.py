"""Video reading."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from os import PathLike
from pathlib import Path

import cv2
import numpy as np

# Frame intervals more than this fraction away from the median count as irregular.
VFR_TOLERANCE = 0.25


class VariableFrameRateWarning(UserWarning):
    """The video's frame intervals are not constant."""


class VideoReader:
    """Iterate over a video's frames as ``(rgb, timestamp_ms)`` pairs.

    ``rgb`` is a (H, W, 3) uint8 array. ``timestamp_ms`` is an int, strictly
    increasing, taken from the container where possible and otherwise from
    ``index * 1000 / fps``.

    Use as a context manager, or call :meth:`close` when done. After a full pass,
    ``timestamps_ms`` holds every timestamp and ``is_variable_frame_rate`` says
    whether the frame intervals were irregular (a warning is also issued).
    """

    def __init__(self, path: str | PathLike[str]):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise OSError(f"could not open video: {self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if not fps or not np.isfinite(fps) or fps <= 0:
            warnings.warn(f"{self.path.name}: no valid fps in container, assuming 25", stacklevel=2)
            fps = 25.0
        self.fps = float(fps)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames_hint = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))  # may be approximate
        self.timestamps_ms: list[int] = []
        self.is_variable_frame_rate: bool | None = None

    def __iter__(self) -> Iterator[tuple[np.ndarray, int]]:
        if self.timestamps_ms:
            raise RuntimeError("VideoReader can only be iterated once")
        frame_ms = 1000.0 / self.fps
        prev = -1
        i = 0
        while True:
            ok, bgr = self._cap.read()
            if not ok:
                break
            pos = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = round(pos) if np.isfinite(pos) and (pos > 0 or i == 0) else -1
            if ts <= prev:  # missing or non-increasing container time: fall back
                ts = max(round(i * frame_ms), prev + 1)
            prev = ts
            self.timestamps_ms.append(ts)
            i += 1
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts
        self._check_frame_rate()

    def _check_frame_rate(self) -> None:
        if len(self.timestamps_ms) < 3:
            self.is_variable_frame_rate = False
            return
        d = np.diff(np.asarray(self.timestamps_ms, dtype=float))
        med = float(np.median(d))
        # Allow 1 ms of rounding (e.g. 33/34 ms at 30 fps).
        irregular = np.abs(d - med) > max(VFR_TOLERANCE * med, 1.5)
        self.is_variable_frame_rate = bool(irregular.any())
        if self.is_variable_frame_rate:
            warnings.warn(
                f"{self.path.name}: variable frame rate ({int(irregular.sum())} irregular "
                f"intervals, median {med:.1f} ms, nominal {1000 / self.fps:.1f} ms). "
                "Timestamps are kept; consider re-encoding to constant frame rate.",
                VariableFrameRateWarning,
                stacklevel=2,
            )

    def close(self) -> None:
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_video(path: str | PathLike[str]) -> VideoReader:
    """Open a video for reading. See :class:`VideoReader`."""
    return VideoReader(path)
