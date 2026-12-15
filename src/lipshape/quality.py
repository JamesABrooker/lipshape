"""Per-frame quality flags and a clip-level quality report."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from lipshape.indices import EYE_OUTER_LEFT, EYE_OUTER_RIGHT, LIPS_ALL
from lipshape.types import LandmarkSequence


@dataclass(frozen=True)
class QualityConfig:
    """Every threshold used by the quality checks.

    Attributes:
        max_yaw, max_pitch, max_roll: Largest allowed head angle either way, in degrees.
            Pitch is stricter than yaw because looking down squashes the vertical mouth
            opening.
        max_spike: Largest allowed spike score (see :func:`spike_scores`), as a
            fraction of the inter-ocular distance.
    """

    max_yaw: float = 30.0
    max_pitch: float = 25.0
    max_roll: float = 20.0
    max_spike: float = 0.05

    def __post_init__(self) -> None:
        for name in ("max_yaw", "max_pitch", "max_roll", "max_spike"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")


@dataclass(frozen=True)
class QualityFlags:
    """One (T,) bool array per check, True where the frame fails it."""

    no_face: np.ndarray
    pose: np.ndarray
    tracking_jump: np.ndarray

    @property
    def any(self) -> np.ndarray:
        """True where the frame fails at least one check."""
        return self.no_face | self.pose | self.tracking_jump


def head_angles(head_pose: np.ndarray) -> np.ndarray:
    """Yaw, pitch and roll in degrees from (T, 4, 4) facial transformation matrices.

    Returns a (T, 3) array, NaN where the matrix is NaN. The rotation is split as
    ``R = Ry(yaw) @ Rx(pitch) @ Rz(roll)``. For an unmirrored video, positive means:

    - yaw: face turned towards the image's right (the subject's left)
    - pitch: face tipped down
    - roll: head tilted anticlockwise in the image
    """
    m = np.asarray(head_pose, dtype=np.float64)
    if m.ndim != 3 or m.shape[1:] != (4, 4):
        raise ValueError(f"head_pose must be (T, 4, 4), got {m.shape}")
    yaw = np.arctan2(m[:, 0, 2], m[:, 2, 2])
    pitch = np.arctan2(-m[:, 1, 2], np.hypot(m[:, 0, 2], m[:, 2, 2]))
    roll = np.arctan2(m[:, 1, 0], m[:, 1, 1])
    return np.degrees(np.stack([yaw, pitch, roll], axis=1))


def spike_scores(seq: LandmarkSequence) -> np.ndarray:
    """How far each frame's lips stand out from both neighbours, as a (T,) array.

    For frame ``t`` with neighbours ``t-1`` and ``t+1``, using the mean distance between
    lip points (x and y only) divided by the clip's median inter-ocular distance::

        score = min(d(t-1, t), d(t, t+1)) - d(t-1, t+1)

    A tracking error jumps away and comes straight back, so both steps are large but the
    neighbours agree, and the score is large. Real movement, even a fast /p/ or /b/
    release, keeps going in one direction, so ``d(t-1, t+1)`` is at least as large as
    either step and the score is about zero or negative.

    NaN where the frame or either neighbour has no face, and for the first and last frame.
    """
    score = np.full(len(seq), np.nan)
    if len(seq) < 3 or not seq.valid.any():
        return score
    points = seq.points.astype(np.float64)
    # One scale per clip, so a badly tracked frame can't change its own threshold.
    # 3D distance, because the 2D one shrinks as the head turns.
    eyes = points[seq.valid, EYE_OUTER_LEFT] - points[seq.valid, EYE_OUTER_RIGHT]
    iod = np.median(np.linalg.norm(eyes, axis=1))

    lips = points[:, list(LIPS_ALL), :2]  # z is too noisy to use here

    def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.linalg.norm(a - b, axis=2).mean(axis=1) / iod

    before, frame, after = lips[:-2], lips[1:-1], lips[2:]
    score[1:-1] = np.minimum(dist(before, frame), dist(frame, after)) - dist(before, after)
    return score


def quality_flags(seq: LandmarkSequence, config: QualityConfig | None = None) -> QualityFlags:
    """Check every frame of ``seq``. Does not change ``seq``.

    - ``no_face``: the frame is not valid. Such frames are not given the other flags.
    - ``pose``: yaw, pitch or roll is beyond its limit, or the pose is missing.
    - ``tracking_jump``: the frame is a one-frame spike: its lips are far from both
      neighbours while the neighbours agree (:func:`spike_scores`). Needs a face in the
      frame and both neighbours, so the first and last frame and the frames next to a
      gap are never flagged.

    Raises:
        ValueError: If ``seq`` has no ``head_pose``, since pose can't be checked.
    """
    config = config or QualityConfig()
    if seq.head_pose is None:
        raise ValueError("quality checks need head_pose, but this sequence has none")
    limits = [config.max_yaw, config.max_pitch, config.max_roll]
    # NaN angles compare False, so a face with no pose is flagged rather than let through.
    pose_ok = (np.abs(head_angles(seq.head_pose)) <= limits).all(axis=1)
    return QualityFlags(
        no_face=~seq.valid,
        pose=seq.valid & ~pose_ok,
        tracking_jump=spike_scores(seq) > config.max_spike,  # NaN compares False
    )


def quality_report(seq: LandmarkSequence, config: QualityConfig | None = None) -> dict[str, Any]:
    """Summarise :func:`quality_flags` for a whole clip as a JSON-serialisable dict.

    Clips are not passed or failed: drop flagged frames instead (see
    :attr:`QualityFlags.any`), and report these fractions in the data card.

    Keys:
        n_frames: Number of frames.
        no_face, pose, tracking_jump: Fraction of all frames failing each check.
        any: Fraction failing at least one check.
        usable: Fraction failing none, ``1 - any``.
        config: The thresholds used.

    All fractions are 0.0 for a clip with no frames.
    """
    config = config or QualityConfig()
    flags = quality_flags(seq, config)
    n = len(seq)

    def fraction(mask: np.ndarray) -> float:
        return float(mask.mean()) if n else 0.0

    return {
        "n_frames": n,
        "no_face": fraction(flags.no_face),
        "pose": fraction(flags.pose),
        "tracking_jump": fraction(flags.tracking_jump),
        "any": fraction(flags.any),
        "usable": fraction(~flags.any),
        "config": asdict(config),
    }
