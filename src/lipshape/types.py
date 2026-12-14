"""Core data types."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from lipshape.indices import N_BLENDSHAPES, N_LANDMARKS

FORMAT_VERSION = 1


def _default_meta() -> dict[str, Any]:
    from lipshape import __version__

    return {"source": None, "speaker": None, "lipshape_version": __version__}


@dataclass
class LandmarkSequence:
    """MediaPipe face landmarks for one video, one row per frame.

    See ``docs/conventions.md`` for coordinates, units and what ``valid`` means.

    Attributes:
        points: (T, 478, 3) float32 landmark coordinates in pixels.
        fps: Frame rate of the source video.
        timestamps_ms: (T,) int64 frame times in milliseconds, increasing.
        valid: (T,) bool, True where a face was detected and points are usable.
        head_pose: Optional (T, 4, 4) float32 facial transformation matrices.
        blendshapes: Optional (T, 52) float32 MediaPipe blendshape scores.
        meta: JSON-serialisable dict; always has ``source``, ``speaker`` and
            ``lipshape_version``.
    """

    points: np.ndarray
    fps: float
    timestamps_ms: np.ndarray
    valid: np.ndarray
    head_pose: np.ndarray | None = None
    blendshapes: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=_default_meta)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float32)
        self.timestamps_ms = np.asarray(self.timestamps_ms, dtype=np.int64)
        self.valid = np.asarray(self.valid, dtype=bool)
        self.fps = float(self.fps)
        if self.head_pose is not None:
            self.head_pose = np.asarray(self.head_pose, dtype=np.float32)
        if self.blendshapes is not None:
            self.blendshapes = np.asarray(self.blendshapes, dtype=np.float32)
        self.meta = {**_default_meta(), **dict(self.meta)}
        self._validate()

    def _validate(self) -> None:
        t = self.points.shape[0] if self.points.ndim == 3 else -1
        if self.points.shape != (t, N_LANDMARKS, 3):
            raise ValueError(
                f"points must be (T, {N_LANDMARKS}, 3), got {self.points.shape}"
            )
        if self.timestamps_ms.shape != (t,):
            raise ValueError(
                f"timestamps_ms must be ({t},), got {self.timestamps_ms.shape}"
            )
        if self.valid.shape != (t,):
            raise ValueError(f"valid must be ({t},), got {self.valid.shape}")
        if self.head_pose is not None and self.head_pose.shape != (t, 4, 4):
            raise ValueError(
                f"head_pose must be ({t}, 4, 4), got {self.head_pose.shape}"
            )
        bs = self.blendshapes
        if bs is not None and bs.shape != (t, N_BLENDSHAPES):
            raise ValueError(
                f"blendshapes must be ({t}, {N_BLENDSHAPES}), got {bs.shape}"
            )
        if not self.fps > 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if t > 1 and not np.all(np.diff(self.timestamps_ms) > 0):
            raise ValueError("timestamps_ms must be strictly increasing")
        if not np.all(np.isfinite(self.points[self.valid])):
            raise ValueError("valid frames must have finite points")
        try:
            json.dumps(self.meta)
        except TypeError as e:
            raise ValueError(f"meta must be JSON-serialisable: {e}") from e

    def __len__(self) -> int:
        return self.points.shape[0]

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    def save(self, path: str | PathLike[str]) -> Path:
        """Save as a compressed ``.npz`` file and return its path."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        arrays: dict[str, np.ndarray] = {
            "format_version": np.array(FORMAT_VERSION),
            "points": self.points,
            "fps": np.array(self.fps),
            "timestamps_ms": self.timestamps_ms,
            "valid": self.valid,
            "meta_json": np.array(json.dumps(self.meta)),
        }
        if self.head_pose is not None:
            arrays["head_pose"] = self.head_pose
        if self.blendshapes is not None:
            arrays["blendshapes"] = self.blendshapes
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | PathLike[str]) -> LandmarkSequence:
        """Load a file written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(
                    f"unsupported LandmarkSequence format version {version} "
                    f"(this lipshape reads {FORMAT_VERSION})"
                )
            return cls(
                points=data["points"],
                fps=float(data["fps"]),
                timestamps_ms=data["timestamps_ms"],
                valid=data["valid"],
                head_pose=data.get("head_pose"),
                blendshapes=data.get("blendshapes"),
                meta=json.loads(str(data["meta_json"])),
            )
