"""Draw landmarks on the source video, to check tracking by eye."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import cv2
import numpy as np

from lipshape.indices import LIPS_INNER, LIPS_OUTER, RIGID
from lipshape.types import LandmarkSequence
from lipshape.video import read_video

# BGR colours
OUTER = (0, 200, 255)  # orange
INNER = (255, 200, 0)  # cyan
RIGID_COLOUR = (0, 255, 0)  # green
OTHER = (160, 160, 160)


def _draw_loop(img: np.ndarray, pts: np.ndarray, idx: tuple[int, ...], colour) -> None:
    loop = np.round(pts[list(idx), :2]).astype(np.int32)
    cv2.polylines(img, [loop], isClosed=True, color=colour, thickness=1, lineType=cv2.LINE_AA)
    for x, y in loop:
        cv2.circle(img, (int(x), int(y)), 2, colour, -1, cv2.LINE_AA)


def render_overlay(
    video: str | PathLike[str],
    seq: LandmarkSequence,
    out: str | PathLike[str],
    *,
    all_points: bool = False,
    crop_mouth: bool = False,
) -> Path:
    """Write a copy of ``video`` with lip contours (and rigid points) drawn on it.

    Frames with ``valid=False`` are labelled "NO FACE". With ``crop_mouth`` the
    output is a 3x zoom on the mouth, which makes small tracking errors visible.
    """
    out = Path(out)
    with read_video(video) as reader:
        size = (reader.width, reader.height)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), reader.fps, size)
        if not writer.isOpened():
            raise OSError(f"could not open {out} for writing")
        try:
            for t, (rgb, _) in enumerate(reader):
                img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if t >= len(seq) or not seq.valid[t]:
                    cv2.putText(img, "NO FACE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (0, 0, 255), 2, cv2.LINE_AA)  # fmt: skip
                else:
                    pts = seq.points[t]
                    if all_points:
                        for x, y in np.round(pts[:, :2]).astype(int):
                            cv2.circle(img, (int(x), int(y)), 1, OTHER, -1)
                    for i in RIGID:
                        x, y = np.round(pts[i, :2]).astype(int)
                        cv2.circle(img, (int(x), int(y)), 3, RIGID_COLOUR, -1, cv2.LINE_AA)
                    _draw_loop(img, pts, LIPS_OUTER, OUTER)
                    _draw_loop(img, pts, LIPS_INNER, INNER)
                    if crop_mouth:
                        img = _zoom_mouth(img, pts)
                cv2.putText(img, f"{t}", (10, size[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
                writer.write(img)
        finally:
            writer.release()
    return out


def _zoom_mouth(img: np.ndarray, pts: np.ndarray, zoom: float = 3.0) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = pts[list(LIPS_OUTER), :2].mean(axis=0)
    m = np.array([[zoom, 0, w / 2 - zoom * cx], [0, zoom, h / 2 - zoom * cy]], dtype=np.float32)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR)
