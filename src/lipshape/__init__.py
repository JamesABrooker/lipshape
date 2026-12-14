"""lipshape: talking-face video to a compact, normalised lip shape vector."""

__version__ = "0.1.0.dev0"

from lipshape.quality import QualityConfig, quality_flags, quality_report
from lipshape.types import LandmarkSequence

__all__ = [
    "LandmarkSequence",
    "QualityConfig",
    "__version__",
    "quality_flags",
    "quality_report",
]
