"""PCA shape space for normalised lip shapes."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from lipshape.normalise import NotFittedError

FORMAT_VERSION = 1


class ShapeSpace:
    """Principal components of lip shapes: a compact, low-dimensional lip vector per frame.

    Choose how many components to keep with exactly one of:

    - ``variance``: the fewest components explaining at least this fraction of the
      variance (default 0.95)
    - ``n_components``: exactly this many
    - ``keep_all=True``: every component (a rotation of the input, nothing discarded)

    With ``whiten=True``, :meth:`transform` scales each component to unit variance over
    the training data.

    Fit it on normalised lip shapes of **training speakers only**
    (:meth:`lipshape.normalise.SpeakerNormaliser.transform`). It only does the maths; which
    speakers count as training is decided in kmsav-pipeline.

    Attributes (after :meth:`fit`):
        n_components_: Number of components kept.
        components_: (n_components_, D) unit-length principal axes, by decreasing variance.
            Each one's sign is fixed so that its largest-magnitude entry is positive.
        explained_variance_: (n_components_,) variance along each kept axis.
        explained_variance_ratio_: (n_components_,) fraction of the total variance.
        full_explained_variance_ratio_: The same for every component, kept or not.
        mean_: (D,) mean of the training shapes.
        n_samples_: Number of training frames.
        speakers_: Speaker IDs the space was fitted on.
        lipshape_version_: Version of lipshape that fitted it.
        meta_: JSON-serialisable notes given to :meth:`fit`, saved with the space.
    """

    def __init__(
        self,
        variance: float | None = None,
        n_components: int | None = None,
        keep_all: bool = False,
        whiten: bool = False,
    ):
        chosen = sum([variance is not None, n_components is not None, bool(keep_all)])
        if chosen > 1:
            raise ValueError("give only one of variance, n_components and keep_all")
        if chosen == 0:
            variance = 0.95
        if variance is not None and not 0 < variance <= 1:
            raise ValueError(f"variance must be in (0, 1], got {variance}")
        if n_components is not None and (int(n_components) != n_components or n_components < 1):
            raise ValueError(f"n_components must be a positive integer, got {n_components}")
        self.variance = None if variance is None else float(variance)
        self.n_components = None if n_components is None else int(n_components)
        self.keep_all = bool(keep_all)
        self.whiten = bool(whiten)
        self.lipshape_version_: str | None = None
        self._fitted = False

    # Fitting

    def fit(
        self,
        shapes: np.ndarray,
        speakers: Iterable[str],
        meta: dict[str, Any] | None = None,
    ) -> ShapeSpace:
        """Fit the principal axes.

        Args:
            shapes: (N, 40, 3) or (N, D) normalised lip shapes. Rows with any NaN (frames
                without a face) are skipped.
            speakers: IDs of the speakers the shapes come from; saved with the space so
                it's clear which speakers are "seen".
            meta: Optional JSON-serialisable notes saved with the space, e.g.
                ``{"divide_std": False, "dataset": "kmsav v1"}``.

        Raises:
            ValueError: If there are fewer than 2 usable rows, or ``n_components`` is
                larger than the data allows.
        """
        x, self._point_shape = self._flatten(np.asarray(shapes, dtype=np.float64))
        x = x[np.isfinite(x).all(axis=1)]
        n, d = x.shape
        if n < 2:
            raise ValueError(f"need at least 2 frames with a face to fit, got {n}")
        meta = dict(meta or {})
        json.dumps(meta)  # fail now, not at save time

        mean = x.mean(axis=0)
        _, sing, vt = np.linalg.svd(x - mean, full_matrices=False)
        # Centred data has at most n - 1 non-trivial axes; drop any beyond that.
        rank = min(n - 1, d)
        sing, vt = sing[:rank], vt[:rank]
        var = sing**2 / (n - 1)
        total = var.sum()
        if total <= 0:
            raise ValueError("all shapes are identical; there is no variance to model")
        ratio = var / total
        # Fix each axis's sign so refits of the same data give the same components.
        flip = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(axis=1)])
        vt *= flip[:, None]

        k = self._choose_k(ratio, max_k=len(var))
        self.mean_ = mean
        self.components_ = vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.full_explained_variance_ratio_ = ratio
        self.n_components_ = k
        self.n_samples_ = n
        self.n_features_ = d
        self.speakers_ = sorted({str(s) for s in speakers})
        self.meta_ = meta
        from lipshape import __version__

        self.lipshape_version_ = __version__
        self._fitted = True
        return self

    def _choose_k(self, ratio: np.ndarray, max_k: int) -> int:
        if self.keep_all:
            return max_k
        if self.n_components is not None:
            if self.n_components > max_k:
                raise ValueError(
                    f"n_components={self.n_components}, but the data has at most {max_k}"
                )
            return self.n_components
        assert self.variance is not None
        # Small tolerance so that e.g. variance=1.0 isn't missed by rounding.
        return int(np.searchsorted(np.cumsum(ratio), self.variance - 1e-12) + 1)

    # Using it

    def transform(self, shapes: np.ndarray) -> np.ndarray:
        """Project (..., 40, 3) or (..., D) shapes to (..., n_components_) coordinates.

        NaN shapes (frames without a face) give NaN coordinates.
        """
        self._check_fitted()
        x, lead = self._flatten_any(shapes)
        z = (x - self.mean_) @ self.components_.T
        if self.whiten:
            z = z / np.sqrt(self.explained_variance_)
        return z.reshape(*lead, self.n_components_)

    def inverse_transform(self, coords: np.ndarray) -> np.ndarray:
        """Map (..., n_components_) coordinates back to shapes, in the layout fitted on.

        Whatever lay along the discarded components is lost, so this gives the closest
        shape the space can represent.
        """
        self._check_fitted()
        z = np.asarray(coords, dtype=np.float64)
        if z.shape[-1:] != (self.n_components_,):
            raise ValueError(f"coords must be (..., {self.n_components_}), got {z.shape}")
        if self.whiten:
            z = z * np.sqrt(self.explained_variance_)
        x = z @ self.components_ + self.mean_
        return x.reshape(*z.shape[:-1], *self._point_shape)

    def reconstruct(self, shapes: np.ndarray) -> np.ndarray:
        """Shapes as the space represents them, in the same layout as ``shapes``.

        ``inverse_transform(transform(shapes))``; the difference from ``shapes`` is what
        the discarded components held.
        """
        shapes = np.asarray(shapes, dtype=np.float64)
        return self.inverse_transform(self.transform(shapes)).reshape(shapes.shape)

    # Saving

    def save(self, path: str | PathLike[str]) -> Path:
        """Save as a compressed ``.npz`` (no pickle) and return its path."""
        arrays = self._to_arrays()
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        np.savez_compressed(path, **arrays)
        return path

    def _to_arrays(self) -> dict[str, np.ndarray]:
        from lipshape import __version__

        self._check_fitted()
        info = {
            "lipshape_version": __version__,
            "speakers": self.speakers_,
            "meta": self.meta_,
            "variance": self.variance,
            "n_components": self.n_components,
            "keep_all": self.keep_all,
            "whiten": self.whiten,
            "point_shape": list(self._point_shape),
            "n_samples": self.n_samples_,
        }
        return {
            "format_version": np.array(FORMAT_VERSION),
            "mean": self.mean_,
            "components": self.components_,
            "explained_variance": self.explained_variance_,
            "full_explained_variance_ratio": self.full_explained_variance_ratio_,
            "info_json": np.array(json.dumps(info)),
        }

    @classmethod
    def load(cls, path: str | PathLike[str]) -> ShapeSpace:
        """Load a space written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            return cls._from_arrays(data)

    @classmethod
    def _from_arrays(cls, data: Mapping[str, np.ndarray]) -> ShapeSpace:
        version = int(data["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(
                f"unsupported ShapeSpace format version {version} "
                f"(this lipshape reads {FORMAT_VERSION})"
            )
        info = json.loads(str(data["info_json"]))
        space = cls(
            variance=info["variance"],
            n_components=info["n_components"],
            keep_all=info["keep_all"],
            whiten=info["whiten"],
        )
        space.mean_ = data["mean"]
        space.components_ = data["components"]
        space.explained_variance_ = data["explained_variance"]
        full = data["full_explained_variance_ratio"]
        space.full_explained_variance_ratio_ = full
        space.n_components_ = len(space.components_)
        space.explained_variance_ratio_ = full[: space.n_components_]
        space.n_features_ = space.components_.shape[1]
        space.n_samples_ = info["n_samples"]
        space.speakers_ = info["speakers"]
        space.meta_ = info["meta"]
        space.lipshape_version_ = info["lipshape_version"]
        space._point_shape = tuple(info["point_shape"])
        space._fitted = True
        return space

    # Helpers

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError("ShapeSpace is not fitted; call fit first")

    @staticmethod
    def _flatten(x: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
        if x.ndim == 3:
            return x.reshape(len(x), -1), x.shape[1:]
        if x.ndim == 2:
            return x, x.shape[1:]
        raise ValueError(f"shapes must be (N, P, 3) or (N, D), got {x.shape}")

    def _flatten_any(self, shapes: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
        x = np.asarray(shapes, dtype=np.float64)
        ps = self._point_shape
        if x.shape[-len(ps) :] == ps:
            lead = x.shape[: x.ndim - len(ps)]
        elif x.shape[-1:] == (self.n_features_,):
            lead = x.shape[:-1]
        else:
            flat = f"({self.n_features_},)"
            want = flat if ps == (self.n_features_,) else f"{ps} or {flat}"
            raise ValueError(f"shapes must end in {want}, got {x.shape}")
        return x.reshape(-1, self.n_features_), lead
