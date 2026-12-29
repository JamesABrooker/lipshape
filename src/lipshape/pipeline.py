"""The whole chain, video to features, driven by one config dict."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from lipshape.align import align, reference_shape
from lipshape.indices import RIGID
from lipshape.measures import MEASURES, compute_measures, interpolate_gaps, smooth
from lipshape.normalise import NotFittedError, SpeakerNormaliser, UnknownSpeakerError
from lipshape.quality import QualityConfig, head_angles, quality_flags
from lipshape.shape_space import ShapeSpace
from lipshape.types import LandmarkSequence

FORMAT_VERSION = 1

#: Every setting, with its default. ``Pipeline(config)`` takes any part of this.
DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "quality": dataclasses.asdict(QualityConfig()),
    "normalise": {"divide_std": False},
    # Give either n_components or variance (the fraction to explain).
    "shape_space": {"n_components": 12, "variance": None, "whiten": False},
    # Window and max_gap are in frames.
    "smoothing": {
        "enabled": True,
        "window": 5,
        "polyorder": 2,
        "velocity_polyorder": 3,
        "max_gap": 3,
    },
}


def make_config(config: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """:data:`DEFAULT_CONFIG` with ``config`` laid over it. Unknown names are an error."""
    out = copy.deepcopy(DEFAULT_CONFIG)
    for section, values in (config or {}).items():
        if section not in out:
            raise ValueError(f"unknown config section {section!r}; choose from {list(out)}")
        if not isinstance(values, Mapping):
            raise ValueError(f"config section {section!r} must be a dict, got {values!r}")
        if unknown := set(values) - set(out[section]):
            raise ValueError(
                f"unknown setting {sorted(unknown)} in {section!r}; "
                f"choose from {list(out[section])}"
            )
        out[section].update(values)
        # Asking for a variance replaces the default number of components.
        if section == "shape_space" and values.get("variance") is not None:
            out[section]["n_components"] = values.get("n_components")
    return out


@dataclasses.dataclass(frozen=True)
class Features:
    """Everything :meth:`Pipeline.run` produces for one clip. ``T`` frames, ``K`` components.

    Attributes:
        coords: (T, K) shape-space coordinates.
        coords_velocity: (T, K) their rates of change, per second.
        measures: (T, 4) aperture, width, jaw and protrusion, in inter-ocular units.
        measures_velocity: (T, 4) their rates of change, per second.
        valid: (T,) True where the four arrays above have values.
        interpolated: (T,) True where those values fill a short gap.
        no_face, pose, tracking_jump: (T,) quality flags, True where the check failed.
        head_angles: (T, 3) yaw, pitch and roll in degrees.
        timestamps_ms: (T,) frame times.
        fps: Frame rate.
        meta: Speaker, source, config, versions and which shape space was used.
    """

    coords: np.ndarray
    coords_velocity: np.ndarray
    measures: np.ndarray
    measures_velocity: np.ndarray
    valid: np.ndarray
    interpolated: np.ndarray
    no_face: np.ndarray
    pose: np.ndarray
    tracking_jump: np.ndarray
    head_angles: np.ndarray
    timestamps_ms: np.ndarray
    fps: float
    meta: dict[str, Any]

    measure_names = MEASURES

    def __len__(self) -> int:
        return len(self.coords)

    @property
    def good(self) -> np.ndarray:
        """(T,) True where the frame passed every quality check. Use these for analysis."""
        return ~(self.no_face | self.pose | self.tracking_jump)

    def save(self, path: str | PathLike[str]) -> Path:
        """Save as a compressed ``.npz`` (no pickle) and return its path."""
        path = _npz(path)
        arrays = {
            f.name: np.asarray(getattr(self, f.name))
            for f in dataclasses.fields(self)
            if f.name != "meta"
        }
        np.savez_compressed(
            path,
            kind=np.array("Features"),
            format_version=np.array(FORMAT_VERSION),
            measure_names=np.array(MEASURES),
            meta_json=np.array(json.dumps(self.meta)),
            **arrays,
        )
        return path

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Features:
        """Load a file written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            _check_kind(data, "Features", path)
            values = {f.name: data[f.name] for f in dataclasses.fields(cls) if f.name != "meta"}
            values["fps"] = float(values["fps"])
            return cls(**values, meta=json.loads(str(data["meta_json"])))


class Pipeline:
    """Extract, check, align, normalise, project, measure and smooth, from one config.

    A fitted pipeline holds what a single clip can't provide: each speaker's alignment
    reference and mean lip shape, and the PCA shape space. ``save`` writes all of it, with
    the config, to one file.

    ::

        pipe = Pipeline().fit({"S01": [seq1, seq2, ...], ...}, train_speakers=["S01", ...])
        pipe.save("space.npz")
        features = Pipeline.load("space.npz").run("clip.mp4", speaker="S01")

    Attributes:
        config: Every setting, defaults filled in.
        normaliser: The fitted :class:`SpeakerNormaliser`.
        space: The fitted :class:`ShapeSpace`; ``None`` before :meth:`fit`.
    """

    def __init__(self, config: Mapping[str, Mapping[str, Any]] | None = None):
        self.config = make_config(config)
        self._quality = QualityConfig(**self.config["quality"])
        self.normaliser = SpeakerNormaliser(**self.config["normalise"])
        ShapeSpace(**self.config["shape_space"])  # check these settings now, not after a long fit
        s = self.config["smoothing"]
        for order in (s["polyorder"], s["velocity_polyorder"]):
            smooth(np.zeros((0, 1)), np.zeros(0, bool), 25.0, s["window"], order)
        interpolate_gaps(np.zeros((0, 1)), np.zeros(0, bool), np.zeros(0), s["max_gap"])
        self.space: ShapeSpace | None = None
        self._references: dict[str, np.ndarray] = {}

    @property
    def speakers(self) -> list[str]:
        """Speakers the pipeline can run on, sorted."""
        return sorted(self._references)

    def fit(
        self,
        seqs_by_speaker: Mapping[str, Sequence[LandmarkSequence]],
        train_speakers: Iterable[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Pipeline:
        """Fit every speaker's reference and mean, then the shape space.

        Only frames that pass the quality checks are used.

        Args:
            seqs_by_speaker: Extracted landmarks (not aligned), keyed by speaker ID.
            train_speakers: Speakers the shape space is fitted on. Default: all of them.
                Leave test speakers out; they still get their own reference and mean.
            meta: Optional JSON-serialisable notes saved with the shape space.
        """
        if isinstance(train_speakers, str):
            raise TypeError("train_speakers must be a list of speaker IDs, not a string")
        train = sorted(seqs_by_speaker if train_speakers is None else set(train_speakers))
        if missing := set(train) - set(seqs_by_speaker):
            raise ValueError(f"no clips given for training speakers {sorted(missing)}")
        if not train:
            raise ValueError("no training speakers to fit the shape space on")
        references, aligned, good = self._align_speakers(seqs_by_speaker)
        normaliser = SpeakerNormaliser(**self.config["normalise"]).fit(aligned, good)
        shapes = np.concatenate(
            [
                normaliser.transform(seq, speaker)[mask]
                for speaker in train
                for seq, mask in zip(aligned[speaker], good[speaker], strict=True)
            ]
        )
        space = ShapeSpace(**self.config["shape_space"]).fit(shapes, train, meta)
        self._references, self.normaliser, self.space = references, normaliser, space
        return self

    def add_speaker(self, speaker: str, seqs: Sequence[LandmarkSequence]) -> Pipeline:
        """Add a new speaker's reference and mean. The shape space doesn't change.

        Use several clips: about 5 clips or 700 good frames, or the mean is unreliable.
        """
        self._check_fitted()
        if speaker in self._references:
            raise ValueError(f"speaker {speaker!r} is already in this pipeline")
        references, aligned, good = self._align_speakers({speaker: seqs})
        self.normaliser.update(aligned, good)
        self._references.update(references)
        return self

    def run(
        self,
        source: str | PathLike[str] | LandmarkSequence,
        speaker: str | None = None,
        *,
        model: str | PathLike[str] | None = None,
    ) -> Features:
        """Features for one clip.

        Frames with no face, or with a tracking jump, are treated as gaps: short ones are
        interpolated, longer ones are NaN. Frames past the head-pose limits keep their
        values but are flagged; see :attr:`Features.good`.

        Args:
            source: A video, an ``.npz`` from ``lipshape extract``, or a sequence.
            speaker: Speaker ID. Default: the one stored in the landmarks.
            model: Path to ``face_landmarker.task``, for videos. Default: cached download.

        Raises:
            UnknownSpeakerError: If the speaker isn't in the pipeline.
        """
        self._check_fitted()
        assert self.space is not None
        if speaker is not None:
            self._reference(speaker)  # fail before a slow extraction
        seq = self._load(source, speaker, model)
        speaker = speaker if speaker is not None else seq.meta.get("speaker")
        if speaker is None:
            raise ValueError("no speaker given, and none is stored in the landmarks")
        speaker = str(speaker)
        reference = self._reference(speaker)

        flags = quality_flags(seq, self._quality)
        usable = seq.valid & ~flags.tracking_jump
        clean = dataclasses.replace(
            align(seq, reference),
            valid=usable,
        )
        clean.points[~usable] = np.nan

        s = self.config["smoothing"]
        measures = compute_measures(
            clean,
            window=s["window"],
            polyorder=s["polyorder"],
            max_gap=s["max_gap"],
            smoothing=s["enabled"],
            velocity_polyorder=s["velocity_polyorder"],
        )
        coords, valid, _ = interpolate_gaps(
            self.space.transform(self.normaliser.transform(clean, speaker)),
            usable,
            seq.timestamps_ms,
            s["max_gap"],
        )
        if s["enabled"]:
            velocity = smooth(coords, valid, seq.fps, s["window"], s["velocity_polyorder"], deriv=1)
            coords = smooth(coords, valid, seq.fps, s["window"], s["polyorder"])
        else:
            velocity = smooth(coords, valid, seq.fps, 3, 1, deriv=1)

        from lipshape import __version__

        return Features(
            coords=coords,
            coords_velocity=velocity,
            measures=measures.values,
            measures_velocity=measures.velocity,
            valid=measures.valid,
            interpolated=measures.interpolated,
            no_face=flags.no_face,
            pose=flags.pose,
            tracking_jump=flags.tracking_jump,
            head_angles=head_angles(seq.head_pose),
            timestamps_ms=seq.timestamps_ms.copy(),
            fps=seq.fps,
            meta={
                "source": seq.meta.get("source"),
                "speaker": speaker,
                "config": self.config,
                "lipshape_version": __version__,
                "shape_space_id": self.shape_space_id,
                "speaker_in_shape_space": speaker in self.space.speakers_,
            },
        )

    @property
    def shape_space_id(self) -> str:
        """Short hash of the shape space. Coordinates are comparable only if it matches."""
        self._check_fitted()
        assert self.space is not None
        parts = [self.space.mean_, self.space.components_]
        if self.space.whiten:
            parts.append(self.space.explained_variance_)
        return hashlib.sha256(b"".join(p.tobytes() for p in parts)).hexdigest()[:12]

    def save(self, path: str | PathLike[str]) -> Path:
        """Save the fitted pipeline as one compressed ``.npz`` (no pickle)."""
        from lipshape import __version__

        self._check_fitted()
        assert self.space is not None
        path = _npz(path)
        info = {
            "config": self.config,
            "speakers": self.speakers,
            "rigid": list(RIGID),
            "lipshape_version": __version__,
        }
        np.savez_compressed(
            path,
            kind=np.array("Pipeline"),
            format_version=np.array(FORMAT_VERSION),
            info_json=np.array(json.dumps(info)),
            references=np.stack([self._references[s] for s in self.speakers]),
            **{f"normaliser/{k}": v for k, v in self.normaliser._to_arrays().items()},
            **{f"space/{k}": v for k, v in self.space._to_arrays().items()},
        )
        return path

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Pipeline:
        """Load a pipeline written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            _check_kind(data, "Pipeline", path)
            info = json.loads(str(data["info_json"]))
            if info["rigid"] != list(RIGID):
                raise ValueError(f"{path} was fitted with different rigid points")
            pipe = cls(info["config"])
            pipe._references = dict(zip(info["speakers"], data["references"], strict=True))

            def part(prefix: str) -> dict[str, np.ndarray]:
                return {k[len(prefix) :]: data[k] for k in data.files if k.startswith(prefix)}

            pipe.normaliser = SpeakerNormaliser._from_arrays(part("normaliser/"))
            pipe.space = ShapeSpace._from_arrays(part("space/"))
        return pipe

    # Helpers

    def _align_speakers(self, seqs_by_speaker):
        references, aligned, good = {}, {}, {}
        for speaker, seqs in seqs_by_speaker.items():
            if isinstance(seqs, (LandmarkSequence, str, bytes)):
                raise TypeError(f"speaker {speaker!r}: expected a list of sequences")
            masks = [~quality_flags(seq, self._quality).any for seq in seqs]
            if not any(m.any() for m in masks):
                raise ValueError(f"speaker {speaker!r} has no frames that pass the quality checks")
            key = str(speaker)
            references[key] = reference_shape(seqs, masks)
            aligned[key] = [align(seq, references[key]) for seq in seqs]
            good[key] = masks
        return references, aligned, good

    def _load(self, source, speaker, model) -> LandmarkSequence:
        if isinstance(source, LandmarkSequence):
            seq = source
        elif Path(source).suffix == ".npz":
            seq = LandmarkSequence.load(source)
        else:
            from lipshape.extract import extract

            seq = extract(source, model=model, speaker=speaker)
        if "alignment" in seq.meta:
            raise ValueError("landmarks are already aligned; give the ones from extract")
        return seq

    def _reference(self, speaker: str) -> np.ndarray:
        try:
            return self._references[str(speaker)]
        except KeyError:
            shown = ", ".join(self.speakers[:5]) + (", ..." if len(self.speakers) > 5 else "")
            raise UnknownSpeakerError(
                f"speaker {speaker!r} is not in this pipeline ({len(self.speakers)} are: {shown}). "
                "Add them with Pipeline.add_speaker, using several of their clips."
            ) from None

    def _check_fitted(self) -> None:
        if self.space is None:
            raise NotFittedError("Pipeline is not fitted; call fit first")


def _npz(path: str | PathLike[str]) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_suffix(".npz")


def _check_kind(data, kind: str, path) -> None:
    found = str(data["kind"]) if "kind" in data.files else "a different lipshape file"
    if found != kind:
        hint = " Create one with `lipshape fit`." if kind == "Pipeline" else ""
        raise ValueError(f"{path} is not a saved {kind} (found {found}).{hint}")
    if (version := int(data["format_version"])) != FORMAT_VERSION:
        raise ValueError(
            f"unsupported {kind} format version {version} (this lipshape reads {FORMAT_VERSION})"
        )
