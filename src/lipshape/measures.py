"""Interpretable lip measures, gap filling and Savitzky-Golay smoothing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from lipshape.indices import (
    CHIN,
    LOWER_LIP_INNER,
    LOWER_LIP_OUTER,
    MOUTH_CORNER_LEFT,
    MOUTH_CORNER_RIGHT,
    NOSE_TIP,
    UPPER_LIP_INNER,
    UPPER_LIP_OUTER,
)
from lipshape.normalise import scale_to_iod
from lipshape.types import LandmarkSequence

MEASURES: tuple[str, ...] = ("aperture", "width", "jaw", "protrusion")


def raw_measures(seq: LandmarkSequence) -> np.ndarray:
    """Per-frame measures of an aligned sequence, in inter-ocular units, as (T, 4).

    Columns, in the order of :data:`MEASURES`:

    - ``aperture``: inner upper to inner lower lip (13-14), 3D distance
    - ``width``: mouth corner to mouth corner (61-291), 3D distance
    - ``jaw``: nose tip to chin (1-152), 3D distance
    - ``protrusion``: how far the lip centre (outer midpoints 0 and 17) is in front of
      the mouth corners, along the camera axis of the aligned face. Positive means the
      centre is nearer the camera. Depth is MediaPipe's noisiest axis, so treat this as
      a rough proxy.

    NaN where the frame is not valid. The sequence must be aligned
    (:func:`lipshape.align.align`): the scale comes from its reference, and protrusion
    needs the aligned depth axis.
    """
    p = scale_to_iod(seq).points.astype(np.float64)

    def dist(a: int, b: int) -> np.ndarray:
        return np.linalg.norm(p[:, a] - p[:, b], axis=1)

    corners_z = (p[:, MOUTH_CORNER_RIGHT, 2] + p[:, MOUTH_CORNER_LEFT, 2]) / 2
    centre_z = (p[:, UPPER_LIP_OUTER, 2] + p[:, LOWER_LIP_OUTER, 2]) / 2
    return np.stack(
        [
            dist(UPPER_LIP_INNER, LOWER_LIP_INNER),
            dist(MOUTH_CORNER_RIGHT, MOUTH_CORNER_LEFT),
            dist(NOSE_TIP, CHIN),
            corners_z - centre_z,  # z grows away from the camera
        ],
        axis=1,
    )


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of each run of True in a 1D bool array."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def interpolate_gaps(
    values: np.ndarray,
    valid: np.ndarray,
    timestamps_ms: np.ndarray,
    max_gap: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill short runs of invalid frames by linear interpolation in time.

    Only gaps of at most ``max_gap`` frames with a valid frame on both sides are filled.
    Longer gaps, and gaps at the start or end, stay invalid (NaN).

    Args:
        values: (T, ...) array; invalid frames may hold anything.
        valid: (T,) bool.
        timestamps_ms: (T,) frame times, used as the interpolation axis.
        max_gap: Longest gap to fill, in frames. 0 fills nothing.

    Returns:
        ``(values, valid, interpolated)``: filled copy of ``values`` (NaN where still
        invalid), the new ``valid``, and a (T,) mask of the frames that were filled.
    """
    values = np.array(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    t = np.asarray(timestamps_ms, dtype=np.float64)
    if values.shape[:1] != valid.shape or t.shape != valid.shape:
        raise ValueError("values, valid and timestamps_ms must have the same length")
    if max_gap < 0:
        raise ValueError(f"max_gap must be >= 0, got {max_gap}")
    filled = np.zeros_like(valid)
    flat = values.reshape(len(values), math.prod(values.shape[1:]))  # -1 fails if empty
    for start, stop in _runs(~valid):
        if start == 0 or stop == len(valid) or stop - start > max_gap:
            continue
        a, b = start - 1, stop  # valid neighbours
        w = ((t[start:stop] - t[a]) / (t[b] - t[a]))[:, None]
        flat[start:stop] = (1 - w) * flat[a] + w * flat[b]
        filled[start:stop] = True
    new_valid = valid | filled
    flat[~new_valid] = np.nan
    return flat.reshape(values.shape), new_valid, filled


def smooth(
    values: np.ndarray,
    valid: np.ndarray,
    fps: float,
    window: int = 5,
    polyorder: int = 2,
    deriv: int = 0,
) -> np.ndarray:
    """Savitzky-Golay smoothing (``deriv=0``) or derivative (``deriv=1``) of (T, ...) values.

    Each run of valid frames is filtered on its own, so nothing is smoothed across a gap.
    A run shorter than ``window`` uses the longest odd window that fits; a run too short
    for that (no longer than ``polyorder``) is left as it is, with NaN derivatives.

    Derivatives are per second (``deriv=1``: units per second), using ``1 / fps`` as the
    frame interval. Invalid frames are NaN.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd number, got {window}")
    if not 0 <= polyorder < window:
        raise ValueError(f"polyorder must be in [0, window), got {polyorder}")
    if deriv < 0:
        raise ValueError(f"deriv must be >= 0, got {deriv}")
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if values.shape[:1] != valid.shape:
        raise ValueError("values and valid must have the same length")
    out = np.full(values.shape, np.nan)
    for start, stop in _runs(valid):
        run = values[start:stop]
        w = min(window, (stop - start) if (stop - start) % 2 else (stop - start - 1))
        if w > polyorder:
            out[start:stop] = savgol_filter(
                run, w, polyorder, deriv=deriv, delta=1.0 / fps, axis=0, mode="interp"
            )
        elif deriv == 0:
            out[start:stop] = run
    return out


@dataclass(frozen=True)
class Measures:
    """Lip measures for one sequence.

    Attributes:
        values: (T, 4) measures in inter-ocular units, columns as in :data:`MEASURES`.
        velocity: (T, 4) their rates of change, in inter-ocular units per second.
        valid: (T,) True where there is a value: frames with a face plus filled gaps.
        interpolated: (T,) True where a short gap was filled.
        timestamps_ms: (T,) frame times.
        fps: Frame rate.
        smoothed: Whether Savitzky-Golay smoothing was applied to ``values``.
    """

    values: np.ndarray
    velocity: np.ndarray
    valid: np.ndarray
    interpolated: np.ndarray
    timestamps_ms: np.ndarray
    fps: float
    smoothed: bool

    names = MEASURES

    def __getitem__(self, name: str) -> np.ndarray:
        """One measure, e.g. ``m["aperture"]``, or its velocity, ``m["aperture_velocity"]``."""
        base = name.removesuffix("_velocity")
        if base != name and base in MEASURES:
            return self.velocity[:, MEASURES.index(base)]
        if name in MEASURES:
            return self.values[:, MEASURES.index(name)]
        raise KeyError(f"unknown measure {name!r}; choose from {MEASURES} (+ '_velocity')")

    def __len__(self) -> int:
        return len(self.values)


def compute_measures(
    seq: LandmarkSequence,
    *,
    window: int = 5,
    polyorder: int = 2,
    max_gap: int = 3,
    smoothing: bool = True,
    velocity_polyorder: int | None = None,
) -> Measures:
    """Measures for an aligned sequence: raw values, short gaps filled, then smoothed.

    1. :func:`raw_measures` per frame.
    2. :func:`interpolate_gaps`: gaps of up to ``max_gap`` frames are filled.
    3. :func:`smooth`: Savitzky-Golay with ``window`` and ``polyorder`` (skipped if
       ``smoothing=False``); velocities from the same filter with ``deriv=1``. Without
       smoothing, velocities are central differences. Smoothed aperture, width and jaw
       are clipped at 0, since the filter can overshoot below it.

    ``velocity_polyorder`` sets the polynomial order for velocities only (default: same
    as ``polyorder``). With ``window=5``, ``polyorder=2`` gives velocities that keep only
    53% of a 4 Hz movement; ``velocity_polyorder=3`` keeps 97%, with the same smoothed
    values. See ``docs/measures.md``.
    """
    raw = raw_measures(seq)
    values, valid, filled = interpolate_gaps(raw, seq.valid, seq.timestamps_ms, max_gap)
    if smoothing:
        out = smooth(values, valid, seq.fps, window, polyorder)
        # The filter can overshoot slightly below zero; distances can't be negative.
        out[:, :3] = np.maximum(out[:, :3], 0.0)
        vpo = polyorder if velocity_polyorder is None else velocity_polyorder
        vel = smooth(values, valid, seq.fps, window, vpo, deriv=1)
    else:
        out = values
        # Central differences per run: a 3-frame, order-1 Savitzky-Golay derivative.
        vel = smooth(values, valid, seq.fps, window=3, polyorder=1, deriv=1)
    return Measures(
        values=out,
        velocity=vel,
        valid=valid,
        interpolated=filled,
        timestamps_ms=np.asarray(seq.timestamps_ms).copy(),
        fps=seq.fps,
        smoothed=smoothing,
    )
