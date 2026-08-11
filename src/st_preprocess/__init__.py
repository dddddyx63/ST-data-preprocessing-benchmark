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
from .metrics import (
    evaluate_gsr,
    evaluate_nc,
    evaluate_sf,
    gene_structure_recovery,
    neighborhood_consistency,
    neighborhood_consistency_scores,
    simulated_fidelity,
)
from .sc_to_st import SCToSTConfig, transform_sc_to_st
from .simulation import simulate_linear_walk, simulate_random_walk

__version__ = "0.3.0"
__all__ = [
    "Preprocessor",
    "StrategySpace",
    "canonical_371_names",
    "preprocess_adata",
    "PlatformRecommendation",
    "preprocess_platform",
    "recommend_strategy",
    "supported_platforms",
    "neighborhood_consistency",
    "neighborhood_consistency_scores",
    "simulated_fidelity",
    "gene_structure_recovery",
    "evaluate_nc",
    "evaluate_sf",
    "evaluate_gsr",
    "simulate_random_walk",
    "simulate_linear_walk",
    "SCToSTConfig",
    "transform_sc_to_st",
]
