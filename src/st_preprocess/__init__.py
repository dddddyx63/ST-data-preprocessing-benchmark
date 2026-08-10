"""Public API for configurable spatial-transcriptomics preprocessing."""

from .api import (
    Preprocessor,
    StrategySpace,
    canonical_371_names,
    preprocess_adata,
)
from .recommend import (
    PlatformRecommendation,
    preprocess_platform,
    recommend_strategy,
    supported_platforms,
)

__version__ = "0.2.0"
__all__ = [
    "Preprocessor",
    "StrategySpace",
    "canonical_371_names",
    "preprocess_adata",
    "PlatformRecommendation",
    "preprocess_platform",
    "recommend_strategy",
    "supported_platforms",
]
