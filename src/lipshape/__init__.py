"""lipshape: talking-face video to a compact, normalised lip shape vector."""

__version__ = "0.1.0"

from lipshape.align import align, reference_shape
from lipshape.measures import Measures, compute_measures
from lipshape.normalise import SpeakerNormaliser, scale_to_iod
from lipshape.pipeline import Features, Pipeline
from lipshape.quality import QualityConfig, quality_flags, quality_report
from lipshape.shape_space import ShapeSpace
from lipshape.types import LandmarkSequence

__all__ = [
    "Features",
    "LandmarkSequence",
    "Measures",
    "Pipeline",
    "QualityConfig",
    "ShapeSpace",
    "SpeakerNormaliser",
    "__version__",
    "align",
    "compute_measures",
    "quality_flags",
    "quality_report",
    "reference_shape",
    "scale_to_iod",
]
