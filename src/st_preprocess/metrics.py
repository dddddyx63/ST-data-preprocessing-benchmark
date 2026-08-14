"""NC, SF, and GSR metrics used by the preprocessing benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd


def _matrix(data: Any) -> np.ndarray:
    value = data.X if hasattr(data, "X") else data
    try:
        from scipy import sparse
        if sparse.issparse(value):
            value = value.toarray()
    except ImportError:
        pass
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError("expression must be a cells-by-genes matrix")
    if not np.isfinite(result).all():
        raise ValueError("expression must contain finite values")
    return result


def _filter_benchmark_counts(
    data: Any,
    min_counts: int,
    labels: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply the benchmark's strict cell filter, then remove zero genes."""
    if min_counts < 0:
        raise ValueError("min_counts must be non-negative")
    matrix = _matrix(data)
    keep_cells = matrix.sum(axis=1) > min_counts
    filtered = matrix[keep_cells]
    if filtered.shape[0] == 0:
        raise ValueError("no cells remain after min-count filtering")
    keep_genes = filtered.sum(axis=0) > 0
    filtered = filtered[:, keep_genes]
    if min(filtered.shape, default=0) < 2:
        raise ValueError("too few cells or genes remain after filtering")

    filtered_labels = None
    if labels is not None:
        values = np.asarray(labels)
        if values.ndim != 1 or len(values) != matrix.shape[0]:
            raise ValueError("labels must contain one value per input cell")
        filtered_labels = values[keep_cells]
    return filtered, filtered_labels


def pca_embedding(matrix: Any, n_components: int = 20) -> np.ndarray:
    """Return the benchmark randomized-SVD PCA embedding."""
    expression = _matrix(matrix)
    if min(expression.shape) < 2:
        raise ValueError("PCA requires at least two cells and one feature")
    centered = expression - expression.mean(axis=0, keepdims=True)
    components = min(n_components, expression.shape[0] - 1,
                     expression.shape[1])
    if components < 1:
        raise ValueError("n_components resolves to zero")
    _, _, vectors = randomized_svd(
        centered, n_components=components, random_state=0, n_iter=4)
    return centered @ vectors.T


def knn_indices(embedding: Any, n_neighbors: int = 50) -> np.ndarray:
    """Return neighbor indices with self-neighbors removed."""
    values = _matrix(embedding)
    if values.shape[0] < 2:
        raise ValueError("KNN requires at least two cells")
    k = min(int(n_neighbors), values.shape[0] - 1)
    if k < 1:
        raise ValueError("n_neighbors must be positive")
    model = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(values)
    raw = model.kneighbors(values, return_distance=False)
    result = np.empty((values.shape[0], k), dtype=np.int64)
    for index, neighbors in enumerate(raw):
        without_self = neighbors[neighbors != index]
        result[index] = without_self[:k]
    return result


def _neighbor_overlap(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape[0] != second.shape[0]:
        raise ValueError("neighbor graphs must contain the same cells")
    total = sum(
        len(np.intersect1d(first[i], second[i], assume_unique=False))
        for i in range(first.shape[0])
    )
    return float(total / first.shape[0])


def neighborhood_consistency_scores(
    expression: Any,
    *,
    n_neighbors: int = 50,
    n_components: int = 20,
    n_repeats: int = 5,
    random_state: int | None = 42,
) -> np.ndarray:
    """Calculate repeated NC scores by splitting genes into random halves.

    The score is the mean number of shared neighbors per cell and therefore
    ranges from zero to ``n_neighbors`` rather than zero to one.
    """
    matrix = _matrix(expression)
    if matrix.shape[1] < 2:
        raise ValueError("NC requires at least two genes")
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive")
    rng = np.random.default_rng(random_state)
    scores = np.empty(n_repeats, dtype=np.float64)
    half = matrix.shape[1] // 2
    for repeat in range(n_repeats):
        order = rng.permutation(matrix.shape[1])
        first = pca_embedding(matrix[:, order[:half]], n_components)
        second = pca_embedding(matrix[:, order[half:]], n_components)
        scores[repeat] = _neighbor_overlap(
            knn_indices(first, n_neighbors),
            knn_indices(second, n_neighbors),
        )
    return scores


def neighborhood_consistency(expression: Any, **kwargs: Any) -> float:
    """Return the mean repeated neighborhood-consistency score."""
    return float(neighborhood_consistency_scores(expression, **kwargs).mean())


def simulated_fidelity(
    ground_truth: Any,
    processed_expression: Any,
    *,
    n_neighbors: int = 50,
    n_components: int = 20,
) -> float:
    """Compare KNN graphs from ground truth and processed expression."""
    truth = pca_embedding(ground_truth, n_components)
    processed = pca_embedding(processed_expression, n_components)
    return _neighbor_overlap(
        knn_indices(truth, n_neighbors),
        knn_indices(processed, n_neighbors),
    )


def gene_structure_recovery(
    expression: Any,
    labels: Sequence[Any],
    *,
    n_neighbors: int = 50,
    n_components: int = 20,
    resolution: float = 1.0,
    max_resolution_steps: int = 20,
    cluster_tolerance: int = 2,
    random_state: int = 0,
) -> float:
    """Calculate GSR as Leiden-clustering adjusted Rand index.

    This function requires the optional benchmark dependencies (AnnData,
    Scanpy, igraph, and leidenalg).
    """
    try:
        import anndata as ad
        import scanpy as sc
    except ImportError as exc:
        raise ImportError(
            "GSR requires `pip install st-preprocess[benchmark]`") from exc

    matrix = _matrix(expression)
    truth = np.asarray(labels)
    if truth.ndim != 1 or len(truth) != matrix.shape[0]:
        raise ValueError("labels must contain one value per cell")
    target = len(np.unique(truth))
    if target < 2:
        raise ValueError("GSR requires at least two true cell types")

    data = ad.AnnData(X=matrix)
    components = min(n_components, data.n_obs - 1, data.n_vars - 1)
    if components < 1:
        raise ValueError("GSR requires at least two cells and two genes")
    sc.pp.pca(data, n_comps=components, random_state=random_state)
    sc.pp.neighbors(
        data, n_neighbors=min(n_neighbors, data.n_obs - 1),
        n_pcs=components, random_state=random_state)

    current = max(float(resolution), 0.01)
    key = "_st_preprocess_leiden"
    for _ in range(max_resolution_steps):
        try:
            sc.tl.leiden(
                data, resolution=current, key_added=key,
                random_state=random_state)
        except ImportError as exc:
            raise ImportError(
                "GSR requires `pip install st-preprocess[benchmark]`"
            ) from exc
        observed = data.obs[key].nunique()
        if target - cluster_tolerance <= observed <= target + cluster_tolerance:
            break
        current = max(
            0.01,
            current + (0.1 if observed < target - cluster_tolerance else -0.1),
        )
    return float(adjusted_rand_score(truth, data.obs[key].to_numpy()))


def evaluate_nc(
    preprocessor: Any,
    data: Any,
    methods: Sequence[str],
    *,
    min_counts: int = 40,
    **metric_kwargs: Any,
) -> pd.DataFrame:
    """Preprocess selected workflows and return repeat-level NC results."""
    counts, _ = _filter_benchmark_counts(data, min_counts)
    rows: dict[str, np.ndarray] = {}
    for name, matrix in preprocessor.transform_stream(counts, methods=methods):
        rows[name] = neighborhood_consistency_scores(matrix, **metric_kwargs)
    if not rows:
        raise RuntimeError("no selected preprocessing workflow produced output")
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.columns = [f"repeat_{i + 1}" for i in range(frame.shape[1])]
    frame["mean"] = frame.mean(axis=1)
    frame.index.name = "method"
    return frame


def evaluate_sf(
    preprocessor: Any,
    counts: Any,
    methods: Sequence[str],
    *,
    trajectories: Sequence[str] = ("random_walk", "linear_walk"),
    min_counts: int = 40,
    random_walk_branch_length: int = 13,
    linear_walk_branch_length: int = 1200,
    random_state: int = 42,
    n_neighbors: int = 50,
    n_components: int = 20,
) -> pd.DataFrame:
    """Run trajectory simulation, preprocessing, and SF scoring."""
    from .simulation import simulate_linear_walk, simulate_random_walk

    raw, _ = _filter_benchmark_counts(counts, min_counts)
    simulators = {
        "random_walk": lambda: simulate_random_walk(
            raw, branch_length=random_walk_branch_length,
            random_state=random_state),
        "linear_walk": lambda: simulate_linear_walk(
            raw, branch_length=linear_walk_branch_length,
            random_state=random_state),
    }
    scores: dict[str, dict[str, float]] = {}
    for trajectory in trajectories:
        if trajectory not in simulators:
            raise ValueError(f"unknown SF trajectory: {trajectory!r}")
        simulated, truth = simulators[trajectory]()
        keep_cells = simulated.sum(axis=1) > 20
        simulated = simulated[keep_cells]
        truth = truth[keep_cells]
        keep_genes = simulated.sum(axis=0) > 0
        simulated = simulated[:, keep_genes]
        truth = truth[:, keep_genes]
        if min(simulated.shape, default=0) < 2:
            raise ValueError(
                "too few simulated cells or genes remain after filtering")
        for name, matrix in preprocessor.transform_stream(
            simulated, methods=methods):
            scores.setdefault(name, {})[trajectory] = simulated_fidelity(
                truth, matrix, n_neighbors=n_neighbors,
                n_components=n_components)
    frame = pd.DataFrame.from_dict(scores, orient="index")
    frame.index.name = "method"
    return frame.loc[:, list(trajectories)]


def evaluate_gsr(
    preprocessor: Any,
    data: Any,
    labels: Sequence[Any],
    methods: Sequence[str],
    *,
    min_counts: int = 40,
    **metric_kwargs: Any,
) -> pd.DataFrame:
    """Preprocess selected workflows and calculate their GSR ARI scores."""
    counts, filtered_labels = _filter_benchmark_counts(
        data, min_counts, labels)
    assert filtered_labels is not None
    scores = {
        name: gene_structure_recovery(
            matrix, filtered_labels, **metric_kwargs)
        for name, matrix in preprocessor.transform_stream(
            counts, methods=methods)
    }
    if not scores:
        raise RuntimeError("no selected preprocessing workflow produced output")
    frame = pd.DataFrame.from_dict(scores, orient="index", columns=["ari"])
    frame.index.name = "method"
    return frame
