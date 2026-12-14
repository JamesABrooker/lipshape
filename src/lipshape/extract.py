"""Video -> MediaPipe face landmarks."""

from __future__ import annotations

from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from lipshape.indices import N_BLENDSHAPES, N_LANDMARKS
from lipshape.types import LandmarkSequence
from lipshape.video import read_video


def _create_landmarker(model: str | PathLike[str]) -> Any:
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def _to_mp_image(rgb: np.ndarray) -> Any:
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def extract(
    video: str | PathLike[str],
    *,
    model: str | PathLike[str] | None = None,
    speaker: str | None = None,
    progress: Callable[[int], None] | None = None,
    _landmarker_factory: Callable[[Path], Any] = _create_landmarker,
    _image_factory: Callable[[np.ndarray], Any] = _to_mp_image,
) -> LandmarkSequence:
    """Run MediaPipe Face Landmarker on every frame of ``video``.

    Frames without a detected face are kept, with ``valid=False`` and NaN
    points, so frame ``t`` always lines up with the video (and its audio).

    Args:
        video: Path to the input video.
        model: Path to ``face_landmarker.task``. Downloaded and cached if None.
        speaker: Speaker ID stored in ``meta``.
        progress: Called with the frame index after each frame.
    """
    if model is None:
        from lipshape.model import model_path

        model = model_path()
    model = Path(model)

    points, valid, pose, blend = [], [], [], []
    nan_points = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
    nan_pose = np.full((4, 4), np.nan, dtype=np.float32)
    nan_blend = np.full(N_BLENDSHAPES, np.nan, dtype=np.float32)

    with read_video(video) as reader, _landmarker_factory(model) as landmarker:
        w, h = reader.width, reader.height
        scale = np.array([w, h, w], dtype=np.float32)  # z uses the x scale
        for i, (rgb, ts) in enumerate(reader):
            result = landmarker.detect_for_video(_image_factory(rgb), ts)
            if result.face_landmarks and len(result.face_landmarks[0]) == N_LANDMARKS:
                lm = result.face_landmarks[0]
                pts = np.array([(p.x, p.y, p.z) for p in lm], dtype=np.float32) * scale
                points.append(pts)
                valid.append(bool(np.isfinite(pts).all()))
                if not valid[-1]:
                    points[-1] = nan_points
                pose.append(
                    np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32)
                    if result.facial_transformation_matrixes
                    else nan_pose
                )
                blend.append(
                    np.array([c.score for c in result.face_blendshapes[0]], dtype=np.float32)
                    if result.face_blendshapes
                    else nan_blend
                )
            else:
                points.append(nan_points)
                valid.append(False)
                pose.append(nan_pose)
                blend.append(nan_blend)
            if progress is not None:
                progress(i)
        fps, timestamps, vfr = reader.fps, reader.timestamps_ms, reader.is_variable_frame_rate

    t = len(points)
    return LandmarkSequence(
        points=np.stack(points) if t else np.zeros((0, N_LANDMARKS, 3), np.float32),
        fps=fps,
        timestamps_ms=np.asarray(timestamps, dtype=np.int64),
        valid=np.asarray(valid, dtype=bool),
        head_pose=np.stack(pose) if t else np.zeros((0, 4, 4), np.float32),
        blendshapes=np.stack(blend) if t else np.zeros((0, N_BLENDSHAPES), np.float32),
        meta={
            "source": str(video),
            "speaker": speaker,
            "width": w,
            "height": h,
            "variable_frame_rate": vfr,
            "model": model.name,
        },
    )
