"""Remove head pose with a similarity transform fitted to rigid (non-lip) points."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lipshape.indices import RIGID
from lipshape.types import LandmarkSequence

_RIGID = list(RIGID)


@dataclass(frozen=True)
class Similarity:
    """``x -> scale * rotation @ x + translation``, possibly one per frame.

    Attributes:
        scale: (...,) uniform scale factors.
        rotation: (..., D, D) proper rotation matrices (determinant +1).
        translation: (..., D) translations.
    """

    scale: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Transform (..., N, D) points; the leading dimensions match the transform's."""
        rotated = np.einsum("...ij,...nj->...ni", self.rotation, points)
        return self.scale[..., None, None] * rotated + self.translation[..., None, :]


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> Similarity:
    """Least-squares similarity transform taking ``src`` points onto ``dst`` (Umeyama, 1991).

    Finds the uniform scale, rotation and translation that minimise
    ``sum ||scale * R @ src_i + t - dst_i||^2``. Reflections are never returned: if the
    best orthogonal fit is a reflection, the closest proper rotation is used instead.

    Args:
        src: (..., N, D) points, e.g. one set per frame.
        dst: (N, D) or (..., N, D) target points, in the same order as ``src``.

    Raises:
        ValueError: On mismatched shapes, fewer than D points, non-finite input or
            ``src`` points that all coincide.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.ndim < 2 or dst.shape[-2:] != src.shape[-2:]:
        raise ValueError(f"src and dst must be (..., N, D) alike, got {src.shape} and {dst.shape}")
    n, d = src.shape[-2:]
    if n < d:
        raise ValueError(f"need at least {d} points, got {n}")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise ValueError("src and dst must be finite")

    mu_src = src.mean(axis=-2)
    mu_dst = dst.mean(axis=-2)
    x = src - mu_src[..., None, :]
    y = dst - mu_dst[..., None, :]
    var_src = (x**2).sum(axis=(-2, -1)) / n
    if np.any(var_src <= 1e-12):
        raise ValueError("src points all coincide")

    cov = np.einsum("...ni,...nj->...ij", y, x) / n
    u, sig, vt = np.linalg.svd(cov)
    # Flip the weakest axis if the orthogonal fit would be a reflection.
    sign = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    sign = np.where(sign == 0, 1.0, sign)
    fix = np.ones(sig.shape)
    fix[..., -1] = sign
    rotation = np.einsum("...ij,...j,...jk->...ik", u, fix, vt)
    scale = (sig * fix).sum(axis=-1) / var_src
    translation = mu_dst - scale[..., None] * np.einsum("...ij,...j->...i", rotation, mu_src)
    return Similarity(scale=scale, rotation=rotation, translation=translation)


# Vertices of MediaPipe's canonical face model, by landmark index, converted to
# lipshape's pixel axes (x right, y down, z away from the camera) by negating y and z.
# Units are roughly cm. Only the orientation is used, to give every reference the same
# upright, frontal pose. Source: mediapipe/modules/face_geometry/data/
# canonical_face_model.obj, Copyright The MediaPipe Authors, Apache License 2.0.
_CANONICAL_VERTICES: dict[int, tuple[float, float, float]] = {
    10: (0.0, -8.261778, -4.481535),  # forehead
    151: (0.0, -6.545390, -5.027311),
    9: (0.0, -4.885979, -5.385258),
    168: (0.0, -3.271027, -5.236015),  # nose bridge
    6: (0.0, -2.473255, -5.788627),
    197: (0.0, -1.728369, -6.316750),
    33: (-4.445859, -2.663991, -3.173422),  # eye outer right
    133: (-1.856432, -2.585245, -3.757904),  # eye inner right
    362: (1.856432, -2.585245, -3.757904),  # eye inner left
    263: (4.445859, -2.663991, -3.173422),  # eye outer left
    21: (-7.087960, -5.434801, -0.099620),  # temple right (not in RIGID)
    251: (7.087960, -5.434801, -0.099620),  # temple left (not in RIGID)
}

#: The canonical face's RIGID points, in RIGID order: the target orientation.
CANONICAL_RIGID = np.array([_CANONICAL_VERTICES[i] for i in RIGID])


def _canonical(shape: np.ndarray) -> np.ndarray:
    """Centre a rigid shape and rotate it to best fit :data:`CANONICAL_RIGID`.

    Size is kept. Every reference then has the same upright, frontal orientation, set by
    a least-squares fit over all rigid points rather than by any single pair of them.
    """
    shape = shape - shape.mean(axis=0)
    rotation = similarity_transform(shape, CANONICAL_RIGID).rotation
    return shape @ rotation.T


def reference_shape(
    seqs: LandmarkSequence | Sequence[LandmarkSequence],
    frames: np.ndarray | Sequence[np.ndarray] | None = None,
    *,
    n_iter: int = 10,
) -> np.ndarray:
    """Mean rigid shape over one or more sequences, as a (len(RIGID), 3) array.

    Head pose differs from frame to frame, so the frames are first aligned to each other
    (generalised Procrustes analysis: align every frame to the current mean, recompute
    the mean, repeat). The result is centred, rotated to the orientation of MediaPipe's
    canonical face (frontal and upright, in pixel axes) and keeps the average size of
    the input, in its units.

    Pass several sequences of one speaker to get a per-speaker reference.

    Args:
        seqs: A sequence, or several (e.g. all clips of one speaker).
        frames: Optional (T,) bool mask per sequence choosing which valid frames to use,
            e.g. ``~quality_flags(seq).any``. Default: every valid frame.
        n_iter: Maximum number of Procrustes iterations.

    Raises:
        ValueError: If no frames are usable.
    """
    if isinstance(seqs, LandmarkSequence):
        seq_list = [seqs]
        masks = None if frames is None else [np.asarray(frames)]
    else:
        seq_list = list(seqs)
        masks = None if frames is None else list(frames)
    if masks is not None and len(masks) != len(seq_list):
        raise ValueError(f"got {len(masks)} frame masks for {len(seq_list)} sequences")

    parts = []
    for i, seq in enumerate(seq_list):
        use = seq.valid.copy()
        if masks is not None:
            mask = np.asarray(masks[i], dtype=bool)
            if mask.shape != use.shape:
                raise ValueError(f"frame mask {i} must be {use.shape}, got {mask.shape}")
            use &= mask
        parts.append(seq.points[use][:, _RIGID].astype(np.float64))
    shapes = np.concatenate(parts) if parts else np.zeros((0, len(_RIGID), 3))
    if len(shapes) == 0:
        raise ValueError("no usable frames to build a reference shape from")

    centred = shapes - shapes.mean(axis=1, keepdims=True)
    size = np.sqrt((centred**2).sum(axis=(1, 2))).mean()  # mean centroid size
    ref = centred[0]
    for _ in range(n_iter):
        new = similarity_transform(centred, ref).apply(centred).mean(axis=0)
        new *= size / np.sqrt((new**2).sum())
        done = np.abs(new - ref).max() < 1e-6 * size
        ref = new
        if done:
            break
    return _canonical(ref)


def align(
    seq: LandmarkSequence,
    reference: np.ndarray | None = None,
    *,
    frames: np.ndarray | None = None,
) -> LandmarkSequence:
    """Remove head pose from every frame of ``seq``.

    For each valid frame, fits a similarity transform (rotation, translation, uniform
    scale) from that frame's ``RIGID`` points to ``reference`` and applies it to all 478
    points. Lip and jaw points take no part in the fit, so their motion relative to the
    head is kept.

    Args:
        seq: Landmarks in pixels, as from :func:`lipshape.extract.extract`.
        reference: (len(RIGID), 3) target shape, e.g. a per-speaker
            :func:`reference_shape`. Default: ``reference_shape(seq, frames)``.
        frames: Only used to build the default reference; see :func:`reference_shape`.

    Returns:
        A new sequence. Points are in the reference's frame and units (still pixels, but
        frontal, upright and centred on the rigid points). Invalid frames stay NaN.
        ``head_pose`` is copied unchanged and still describes the original video.
        ``meta["alignment"]`` records the reference and the rigid indices.
    """
    if reference is None:
        reference = reference_shape(seq, frames)
    reference = np.asarray(reference, dtype=np.float64)
    if reference.shape != (len(_RIGID), 3):
        raise ValueError(f"reference must be ({len(_RIGID)}, 3), got {reference.shape}")

    points = np.full(seq.points.shape, np.nan, dtype=np.float32)
    if seq.valid.any():
        raw = seq.points[seq.valid].astype(np.float64)
        transform = similarity_transform(raw[:, _RIGID], reference)
        points[seq.valid] = transform.apply(raw)

    meta = {
        **seq.meta,
        "alignment": {
            "rigid": _RIGID,
            "reference": np.round(reference, 4).tolist(),
        },
    }
    return dataclasses.replace(
        seq,
        points=points,
        head_pose=None if seq.head_pose is None else seq.head_pose.copy(),
        blendshapes=None if seq.blendshapes is None else seq.blendshapes.copy(),
        meta=meta,
    )
