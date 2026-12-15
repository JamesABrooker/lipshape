"""lipshape: talking-face video to a compact, normalised lip shape vector."""

__version__ = "0.1.0.dev0"

from lipshape.align import align, reference_shape
from lipshape.normalise import SpeakerNormaliser, scale_to_iod
from lipshape.quality import QualityConfig, quality_flags, quality_report
from lipshape.types import LandmarkSequence

__all__ = [
    "LandmarkSequence",
    "QualityConfig",
    "SpeakerNormaliser",
    "__version__",
    "align",
    "quality_flags",
    "quality_report",
    "reference_shape",
    "scale_to_iod",
]
