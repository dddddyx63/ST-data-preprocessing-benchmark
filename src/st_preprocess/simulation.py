"""Trajectory simulations used by the simulated-fidelity benchmark."""

from __future__ import annotations

import numpy as np


def _validate_counts(counts: np.ndarray) -> np.ndarray:
    matrix = np.asarray(counts, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("counts must be a cells-by-genes matrix")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("counts must contain finite, non-negative values")
    keep_cells = matrix.sum(axis=1) > 0
    keep_genes = matrix.sum(axis=0) > 0
    matrix = matrix[np.ix_(keep_cells, keep_genes)]
    if min(matrix.shape) < 2:
        raise ValueError("simulation requires at least two cells and two genes")
    return matrix


def _log_normalize(counts_gc: np.ndarray) -> np.ndarray:
    totals = counts_gc.sum(axis=0)
    totals = np.where(totals > 0, totals, 1.0)
    size_factors = totals / totals.mean()
    return np.log1p(counts_gc / size_factors[np.newaxis, :])


def _negative_binomial_size(counts_gc: np.ndarray) -> np.ndarray:
    mean = counts_gc.mean(axis=1)
    variance = counts_gc.var(axis=1)
    alpha = np.maximum(
        (variance - mean) / np.maximum(mean**2, 1e-10), 0.0)
    alpha = np.where(np.isfinite(alpha), alpha, 0.01)
    size = np.full_like(alpha, 1e6)
    np.divide(1.0, alpha, out=size, where=alpha > 1e-6)
    return size


def _sample_counts(
    reference_gc: np.ndarray,
    delta_gc: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    variance = np.maximum(_log_normalize(reference_gc).var(axis=1), 0.01)
    row_variance = delta_gc.var(axis=1)
    scale = np.sqrt(variance / np.maximum(row_variance, 1e-10))
    delta_gc = (
        delta_gc - delta_gc.mean(axis=1, keepdims=True)
    ) * scale[:, np.newaxis]

    log_fraction = np.log(reference_gc.sum(axis=1) / reference_gc.sum())
    baseline = log_fraction - variance / 2.0
    library_sizes = reference_gc.sum(axis=0)
    mean_gc = np.exp(baseline[:, np.newaxis] + delta_gc) * library_sizes
    size = _negative_binomial_size(reference_gc)
    simulated = rng.negative_binomial(
        n=size[:, np.newaxis] * np.ones((1, reference_gc.shape[1])),
        p=size[:, np.newaxis]
        / (size[:, np.newaxis] + np.maximum(mean_gc, 1e-10)),
    )
    return simulated.astype(np.float64), delta_gc


def simulate_random_walk(
    counts: np.ndarray,
    *,
    branch_length: int = 13,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a branching random walk from cells-by-genes raw counts.

    Returns simulated counts and the ground-truth log-expression offsets, both
    in cells-by-genes orientation.
    """
    if branch_length < 1:
        raise ValueError("branch_length must be positive")
    reference = _validate_counts(counts).T
    rng = np.random.default_rng(random_state)
    n_genes, n_cells = reference.shape
    delta = np.empty((n_genes, n_cells), dtype=np.float64)

    for index in range(n_cells):
        if index == 0:
            parent = 0
            step = rng.standard_normal(n_genes)
        elif index % branch_length == 0:
            parent = int(rng.integers(0, index))
            step = rng.standard_normal(n_genes) + delta[:, parent]
        else:
            parent = index - 1
            step = rng.standard_normal(n_genes) + delta[:, parent]
        delta[:, index] = step

    simulated, truth = _sample_counts(reference, delta, rng)
    return simulated.T, truth.T


def simulate_linear_walk(
    counts: np.ndarray,
    *,
    branch_length: int = 1200,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate piecewise linear trajectories from cells-by-genes counts."""
    if branch_length < 1:
        raise ValueError("branch_length must be positive")
    reference = _validate_counts(counts).T
    rng = np.random.default_rng(random_state)
    n_genes, n_cells = reference.shape
    delta = np.empty((n_genes, n_cells), dtype=np.float64)
    branch_index = 0
    start = rng.standard_normal(n_genes)
    end = rng.standard_normal(n_genes)

    for index in range(n_cells):
        if index == 0:
            start = rng.standard_normal(n_genes)
            end = rng.standard_normal(n_genes)
            branch_index = 0
        elif index % branch_length == 0:
            start_id = int(rng.integers(0, index))
            start = rng.standard_normal(n_genes) * 0.1 + delta[:, start_id]
            end = rng.standard_normal(n_genes) * 5.0
            branch_index = 0
        else:
            branch_index += 1
        fraction = branch_index / branch_length
        mean = start + (end - start) * fraction
        delta[:, index] = rng.standard_normal(n_genes) * 0.1 + mean

    simulated, truth = _sample_counts(reference, delta, rng)
    return simulated.T, truth.T
