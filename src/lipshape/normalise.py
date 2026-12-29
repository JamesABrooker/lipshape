"""Scale aligned landmarks by inter-ocular distance and remove each speaker's mean lip shape."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path

import numpy as np

from lipshape.indices import EYE_OUTER_LEFT, EYE_OUTER_RIGHT, LIPS_ALL
from lipshape.types import LandmarkSequence

FORMAT_VERSION = 1
LIP_POINTS: tuple[int, ...] = LIPS_ALL


class UnknownSpeakerError(LookupError):
    """The normaliser has no statistics for this speaker."""


class NotFittedError(RuntimeError):
    """The normaliser was used before :meth:`SpeakerNormaliser.fit`."""


def inter_ocular_distance(seq: LandmarkSequence) -> float:
    """Distance between the outer eye corners (33-263) of the alignment reference.

    After alignment every frame's rigid points are fitted to the reference, so its eye
    distance is the sequence's scale. Using it, instead of measuring each frame, keeps
    eye-tracking noise out of the lip shapes.

    Raises:
        ValueError: If ``seq`` has not been through :func:`lipshape.align.align`.
    """
    alignment = seq.meta.get("alignment")
    if not alignment:
        raise ValueError("sequence is not aligned; run lipshape.align.align first")
    rigid = list(alignment["rigid"])
    ref = np.asarray(alignment["reference"], dtype=np.float64)
    return float(
        np.linalg.norm(ref[rigid.index(EYE_OUTER_LEFT)] - ref[rigid.index(EYE_OUTER_RIGHT)])
    )


def scale_to_iod(seq: LandmarkSequence) -> LandmarkSequence:
    """Divide an aligned sequence's points by its inter-ocular distance.

    Returns a new sequence in inter-ocular units: the outer eye corners are 1 apart.
    ``meta["iod_px"]`` records the distance divided by. A sequence that is already
    scaled is returned unchanged.
    """
    if "iod_px" in seq.meta:
        return seq
    iod = inter_ocular_distance(seq)
    return dataclasses.replace(
        seq,
        points=seq.points / np.float32(iod),
        head_pose=None if seq.head_pose is None else seq.head_pose.copy(),
        blendshapes=None if seq.blendshapes is None else seq.blendshapes.copy(),
        meta={**seq.meta, "iod_px": round(iod, 6)},
    )


def lip_shapes(seq: LandmarkSequence) -> np.ndarray:
    """(T, 40, 3) lip points of an aligned sequence, in inter-ocular units.

    NaN where the frame is not valid.
    """
    return scale_to_iod(seq).points[:, list(LIP_POINTS)].astype(np.float64)


@dataclasses.dataclass
class _Stats:
    mean: np.ndarray  # (40, 3)
    std: float
    n_frames: int


class SpeakerNormaliser:
    """Per-speaker lip-shape normalisation.

    :meth:`fit` stores each speaker's mean lip shape (in inter-ocular units) and the
    overall spread of their lip points. :meth:`transform` subtracts the mean, and with
    ``divide_std=True`` also divides by the spread, so speakers who move their lips more
    or less than others end up on the same scale.

    The spread is one number per speaker (RMS distance of the lip points from their mean
    position), not one per coordinate, so the relative size of different movements is
    kept. Per-coordinate scaling would blow noisy, barely-moving coordinates (e.g. depth
    at the mouth corners) up to the size of real movement.

    Inputs must be aligned (:func:`lipshape.align.align`). Use one per-speaker reference
    for all of a speaker's clips, both when fitting and when transforming.
    """

    def __init__(self, divide_std: bool = False):
        self.divide_std = bool(divide_std)
        self._stats: dict[str, _Stats] = {}

    @property
    def speakers(self) -> list[str]:
        """Speakers with fitted statistics, sorted."""
        return sorted(self._stats)

    def n_frames(self, speaker: str) -> int:
        """Number of frames the speaker's statistics were computed from."""
        return self._get(speaker).n_frames

    def mean_shape(self, speaker: str) -> np.ndarray:
        """The speaker's (40, 3) mean lip shape, in inter-ocular units."""
        return self._get(speaker).mean.copy()

    def fit(
        self,
        seqs_by_speaker: Mapping[str, Sequence[LandmarkSequence]],
        frames: Mapping[str, Sequence[np.ndarray]] | None = None,
    ) -> SpeakerNormaliser:
        """Compute each speaker's statistics; replaces any from a previous fit.

        Args:
            seqs_by_speaker: Aligned sequences, keyed by speaker ID.
            frames: Optional (T,) bool masks, one per sequence in the same layout,
                choosing which valid frames to use, e.g. ``~quality_flags(seq).any``.
                Default: every valid frame. Every frame counts equally, so longer clips
                weigh more.

        Raises:
            ValueError: If a speaker has no usable frames, the masks don't match, or
                ``divide_std`` is set and a speaker's lips never move.
        """
        if not seqs_by_speaker:
            raise ValueError("no speakers to fit")
        stats = {}
        for speaker, seqs in seqs_by_speaker.items():
            if isinstance(seqs, (LandmarkSequence, str, bytes)):
                raise TypeError(f"speaker {speaker!r}: expected a list of sequences")
            masks = None if frames is None else frames.get(speaker)
            if masks is not None and len(masks) != len(seqs):
                raise ValueError(
                    f"speaker {speaker!r}: {len(masks)} frame masks for {len(seqs)} sequences"
                )
            parts = []
            for i, seq in enumerate(seqs):
                use = seq.valid.copy()
                if masks is not None:
                    mask = np.asarray(masks[i], dtype=bool)
                    if mask.shape != use.shape:
                        raise ValueError(
                            f"speaker {speaker!r}, sequence {i}: mask must be {use.shape}, "
                            f"got {mask.shape}"
                        )
                    use &= mask
                parts.append(lip_shapes(seq)[use])
            shapes = np.concatenate(parts) if parts else np.zeros((0, len(LIP_POINTS), 3))
            if len(shapes) == 0:
                raise ValueError(f"speaker {speaker!r} has no usable frames")
            mean = shapes.mean(axis=0)
            std = float(np.sqrt(((shapes - mean) ** 2).sum(axis=-1).mean()))
            if self.divide_std and std <= 1e-9:
                raise ValueError(f"speaker {speaker!r}: lips never move, can't divide by std")
            stats[str(speaker)] = _Stats(mean=mean, std=std, n_frames=len(shapes))
        self._stats = stats
        return self

    def update(
        self,
        seqs_by_speaker: Mapping[str, Sequence[LandmarkSequence]],
        frames: Mapping[str, Sequence[np.ndarray]] | None = None,
    ) -> SpeakerNormaliser:
        """Like :meth:`fit`, but keeps the speakers already fitted (replacing any given again)."""
        new = SpeakerNormaliser(self.divide_std).fit(seqs_by_speaker, frames)
        self._stats = {**self._stats, **new._stats}
        return self

    def transform(self, seq: LandmarkSequence, speaker: str | None = None) -> np.ndarray:
        """Normalised (T, 40, 3) lip shapes for one aligned sequence.

        Args:
            seq: An aligned sequence.
            speaker: Speaker ID. Default: ``seq.meta["speaker"]``.

        Returns:
            Lip shapes minus the speaker's mean (divided by their spread if
            ``divide_std``). NaN where the frame is not valid.

        Raises:
            UnknownSpeakerError: If the speaker was not fitted.
        """
        stats = self._get(self._speaker(seq, speaker))
        out = lip_shapes(seq) - stats.mean
        if self.divide_std:
            out /= stats.std
        return out

    def inverse_transform(self, shapes: np.ndarray, speaker: str) -> np.ndarray:
        """Undo :meth:`transform`: (..., 40, 3) normalised shapes back to inter-ocular units."""
        stats = self._get(speaker)
        shapes = np.asarray(shapes, dtype=np.float64)
        if self.divide_std:
            shapes = shapes * stats.std
        return shapes + stats.mean

    def save(self, path: str | PathLike[str]) -> Path:
        """Save the fitted statistics as a compressed ``.npz`` and return its path."""
        arrays = self._to_arrays()
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        np.savez_compressed(path, **arrays)
        return path

    def _to_arrays(self) -> dict[str, np.ndarray]:
        from lipshape import __version__

        if not self._stats:
            raise NotFittedError("nothing to save; call fit first")
        speakers = self.speakers
        meta = {
            "speakers": speakers,
            "divide_std": self.divide_std,
            "lip_points": list(LIP_POINTS),
            "lipshape_version": __version__,
        }
        return {
            "format_version": np.array(FORMAT_VERSION),
            "means": np.stack([self._stats[s].mean for s in speakers]),
            "stds": np.array([self._stats[s].std for s in speakers]),
            "n_frames": np.array([self._stats[s].n_frames for s in speakers], dtype=np.int64),
            "meta_json": np.array(json.dumps(meta)),
        }

    @classmethod
    def load(cls, path: str | PathLike[str]) -> SpeakerNormaliser:
        """Load statistics written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            return cls._from_arrays(data)

    @classmethod
    def _from_arrays(cls, data: Mapping[str, np.ndarray]) -> SpeakerNormaliser:
        version = int(data["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(
                f"unsupported SpeakerNormaliser format version {version} "
                f"(this lipshape reads {FORMAT_VERSION})"
            )
        meta = json.loads(str(data["meta_json"]))
        if meta["lip_points"] != list(LIP_POINTS):
            raise ValueError("file was fitted on different lip points")
        norm = cls(divide_std=meta["divide_std"])
        means, stds = data["means"], data["stds"]
        norm._stats = {
            s: _Stats(mean=means[i], std=float(stds[i]), n_frames=int(n))
            for i, (s, n) in enumerate(zip(meta["speakers"], data["n_frames"], strict=True))
        }
        return norm

    def _speaker(self, seq: LandmarkSequence, speaker: str | None) -> str:
        speaker = speaker if speaker is not None else seq.meta.get("speaker")
        if speaker is None:
            raise ValueError("no speaker given and seq.meta['speaker'] is not set")
        return str(speaker)

    def _get(self, speaker: str) -> _Stats:
        if not self._stats:
            raise NotFittedError("SpeakerNormaliser is not fitted; call fit first")
        try:
            return self._stats[speaker]
        except KeyError:
            shown = ", ".join(self.speakers[:5]) + (", ..." if len(self._stats) > 5 else "")
            raise UnknownSpeakerError(
                f"speaker {speaker!r} was not fitted ({len(self._stats)} fitted: {shown}). "
                "Fit on this speaker's clips first."
            ) from None
