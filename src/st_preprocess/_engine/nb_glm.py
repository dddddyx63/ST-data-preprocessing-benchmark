"""Numerical routines for intercept-only negative-binomial GLMs.

Matrices use the benchmark convention: genes by cells.  The model is

    log(mu_ij) = beta_i + log(size_factor_j)

with ``Var(Y_ij) = mu_ij + alpha_i * mu_ij**2``.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq, minimize_scalar
from scipy.special import digamma, gammaln, polygamma, xlogy


ArrayLikeAlpha = Union[float, np.ndarray]
DEFAULT_ALPHA_SAMPLE_CELLS = 2_000


@dataclass(frozen=True)
class NBFitDiagnostics:
    converged: np.ndarray
    iterations: np.ndarray
    solver: tuple[str, ...]
    score: np.ndarray


@dataclass(frozen=True)
class DispersionFit:
    raw: np.ndarray
    trend: np.ndarray
    shrunken: np.ndarray
    poisson: np.ndarray


@dataclass(frozen=True)
class NBResidualFit:
    residuals: np.ndarray
    beta: np.ndarray
    alpha: np.ndarray
    diagnostics: NBFitDiagnostics
    dispersion: Optional[DispersionFit] = None


def validate_inputs(
    counts: np.ndarray,
    size_factors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(counts, dtype=np.float64)
    sf = np.asarray(size_factors, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError("counts must be a two-dimensional genes-by-cells matrix")
    if sf.ndim != 1 or sf.shape[0] != counts.shape[1]:
        raise ValueError("size_factors must have one value per cell")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("counts must be finite and non-negative")
    if not np.all(np.isfinite(sf)) or np.any(sf <= 0):
        raise ValueError("size_factors must be finite and strictly positive")
    return counts, sf


def _resolve_alpha(alpha: ArrayLikeAlpha, n_genes: int) -> np.ndarray:
    values = np.asarray(alpha, dtype=np.float64)
    try:
        values = np.broadcast_to(values, (n_genes,)).copy()
    except ValueError as exc:
        raise ValueError("alpha must be scalar or have one value per gene") from exc
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("alpha must be finite and non-negative")
    return values


def _nb_log_likelihood(y: np.ndarray, mu: np.ndarray, alpha: float) -> float:
    if alpha <= 1e-12:
        return float(np.sum(xlogy(y, mu) - mu - gammaln(y + 1.0)))
    size = 1.0 / alpha
    return float(np.sum(
        gammaln(y + size) - gammaln(size) - gammaln(y + 1.0)
        + size * (np.log(size) - np.log(size + mu))
        + y * (np.log(mu) - np.log(size + mu))
    ))


def _score_information(
    y: np.ndarray,
    sf: np.ndarray,
    beta: float,
    alpha: float,
    cell_chunk_size: int,
) -> tuple[float, float, float]:
    score = 0.0
    observed = 0.0
    fisher = 0.0
    rate = np.exp(np.clip(beta, -745.0, 700.0))
    for start in range(0, y.size, cell_chunk_size):
        stop = min(start + cell_chunk_size, y.size)
        yc = y[start:stop]
        mu = rate * sf[start:stop]
        denominator = 1.0 + alpha * mu
        score += float(np.sum((yc - mu) / denominator))
        observed += float(np.sum(
            mu * (1.0 + alpha * yc) / np.square(denominator)))
        fisher += float(np.sum(mu / denominator))
    return score, observed, fisher


def _fit_one_intercept(
    y: np.ndarray,
    sf: np.ndarray,
    alpha: float,
    *,
    tolerance: float,
    max_iterations: int,
    cell_chunk_size: int,
) -> tuple[float, bool, int, str, float]:
    total = float(np.sum(y))
    if total == 0.0:
        return -np.inf, True, 0, "zero", 0.0
    beta = float(np.log(total / np.sum(sf)))
    if alpha <= 1e-12:
        score, _, _ = _score_information(
            y, sf, beta, 0.0, cell_chunk_size)
        return beta, True, 0, "poisson", score

    current_mu = np.exp(beta) * sf
    current_ll = _nb_log_likelihood(y, current_mu, alpha)
    for iteration in range(1, max_iterations + 1):
        score, observed, fisher = _score_information(
            y, sf, beta, alpha, cell_chunk_size)
        scale = max(1.0, total)
        if abs(score) <= tolerance * scale:
            return beta, True, iteration, "newton", score
        information = observed if observed > 0 and np.isfinite(observed) else fisher
        if information <= 0 or not np.isfinite(information):
            break
        step = float(np.clip(score / information, -5.0, 5.0))
        accepted = False
        for _ in range(30):
            candidate = beta + step
            mu = np.exp(np.clip(candidate, -745.0, 700.0)) * sf
            candidate_ll = _nb_log_likelihood(y, mu, alpha)
            if np.isfinite(candidate_ll) and candidate_ll >= current_ll - 1e-12:
                beta = candidate
                current_ll = candidate_ll
                accepted = True
                break
            step *= 0.5
        if not accepted:
            # Fisher scoring is less aggressive when observed curvature is poor.
            if fisher > 0 and np.isfinite(fisher):
                step = float(np.clip(score / fisher, -2.0, 2.0))
                for _ in range(30):
                    candidate = beta + step
                    mu = np.exp(np.clip(candidate, -745.0, 700.0)) * sf
                    candidate_ll = _nb_log_likelihood(y, mu, alpha)
                    if np.isfinite(candidate_ll) and candidate_ll >= current_ll - 1e-12:
                        beta = candidate
                        current_ll = candidate_ll
                        accepted = True
                        break
                    step *= 0.5
            if not accepted:
                break

    def score_at(value: float) -> float:
        return _score_information(
            y, sf, value, alpha, cell_chunk_size)[0]

    lower = beta - 2.0
    upper = beta + 2.0
    for _ in range(40):
        if score_at(lower) >= 0 and score_at(upper) <= 0:
            root = float(brentq(
                score_at, lower, upper, xtol=tolerance, rtol=1e-14,
                maxiter=max_iterations * 4,
            ))
            final_score = score_at(root)
            return root, True, max_iterations, "brentq", final_score
        lower -= 2.0
        upper += 2.0

    objective = lambda value: -_nb_log_likelihood(
        y, np.exp(np.clip(value, -745.0, 700.0)) * sf, alpha)
    result = minimize_scalar(
        objective, bounds=(beta - 80.0, beta + 80.0), method="bounded",
        options={"xatol": tolerance, "maxiter": max_iterations * 10},
    )
    if result.success and np.isfinite(result.x):
        final_score = score_at(float(result.x))
        if abs(final_score) <= max(1e-7, tolerance * max(1.0, total)):
            return (
                float(result.x), True, max_iterations, "bounded", final_score,
            )
    raise RuntimeError("NB intercept fit failed to converge")


def fit_nb_intercepts(
    counts: np.ndarray,
    size_factors: np.ndarray,
    alpha: ArrayLikeAlpha,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 100,
    gene_block_size: int = 256,
    cell_chunk_size: int = 8192,
) -> tuple[np.ndarray, NBFitDiagnostics]:
    counts, sf = validate_inputs(counts, size_factors)
    alpha_values = _resolve_alpha(alpha, counts.shape[0])
    if gene_block_size <= 0 or cell_chunk_size <= 0:
        raise ValueError("block and chunk sizes must be positive")

    totals = counts.sum(axis=1)
    beta = np.full(counts.shape[0], -np.inf, dtype=np.float64)
    nonzero = totals > 0
    beta[nonzero] = np.log(totals[nonzero] / np.sum(sf))
    converged = np.zeros(counts.shape[0], dtype=bool)
    iterations = np.zeros(counts.shape[0], dtype=np.int32)
    score = np.empty(counts.shape[0], dtype=np.float64)
    solvers: list[str] = [""] * counts.shape[0]
    zero = ~nonzero
    converged[zero] = True
    solvers = ["zero" if value else "" for value in zero]
    score[zero] = 0.0

    poisson = nonzero & (alpha_values <= 1e-12)
    converged[poisson] = True
    for gene in np.flatnonzero(poisson):
        solvers[gene] = "poisson"
    score[poisson] = 0.0

    for block_start in range(0, counts.shape[0], gene_block_size):
        block_stop = min(block_start + gene_block_size, counts.shape[0])
        block_indices = np.arange(block_start, block_stop)
        active = nonzero[block_indices] & (alpha_values[block_indices] > 1e-12)
        block_counts = counts[block_start:block_stop]

        for iteration in range(1, max_iterations + 1):
            local = np.flatnonzero(active)
            if len(local) == 0:
                break
            genes = block_indices[local]
            rates = np.exp(np.clip(beta[genes], -745.0, 700.0))
            alpha_block = alpha_values[genes]
            block_score = np.zeros(len(genes), dtype=np.float64)
            block_information = np.zeros(len(genes), dtype=np.float64)
            for cell_start in range(0, counts.shape[1], cell_chunk_size):
                cell_stop = min(
                    cell_start + cell_chunk_size, counts.shape[1])
                y = block_counts[local, cell_start:cell_stop]
                mu = rates[:, None] * sf[None, cell_start:cell_stop]
                denominator = 1.0 + alpha_block[:, None] * mu
                block_score += np.sum((y - mu) / denominator, axis=1)
                block_information += np.sum(
                    mu * (1.0 + alpha_block[:, None] * y)
                    / np.square(denominator), axis=1)

            threshold = tolerance * np.maximum(1.0, totals[genes])
            done = np.abs(block_score) <= threshold
            if np.any(done):
                done_genes = genes[done]
                converged[done_genes] = True
                iterations[done_genes] = iteration
                score[done_genes] = block_score[done]
                for gene in done_genes:
                    solvers[gene] = "vectorized-newton"
                active[local[done]] = False

            remaining = ~done
            invalid = (
                ~np.isfinite(block_information[remaining])
                | (block_information[remaining] <= 0)
            )
            if np.any(remaining) and not np.any(invalid):
                remaining_genes = genes[remaining]
                step = np.clip(
                    block_score[remaining] / block_information[remaining],
                    -2.0, 2.0)
                beta[remaining_genes] += step
            elif np.any(invalid):
                # Leave invalid-curvature genes for the scalar robust solvers.
                active[local[remaining][invalid]] = False

        pending = block_indices[
            nonzero[block_indices] & ~converged[block_indices]]
        for gene in pending:
            result = _fit_one_intercept(
                counts[gene], sf, float(alpha_values[gene]),
                tolerance=tolerance,
                max_iterations=max_iterations,
                cell_chunk_size=cell_chunk_size,
            )
            beta[gene], converged[gene], iterations[gene], solvers[gene], score[gene] = result
    diagnostics = NBFitDiagnostics(
        converged=converged,
        iterations=iterations,
        solver=tuple(solvers),
        score=score,
    )
    return beta, diagnostics


def fitted_means(beta: np.ndarray, size_factors: np.ndarray) -> np.ndarray:
    beta = np.asarray(beta, dtype=np.float64)
    sf = np.asarray(size_factors, dtype=np.float64)
    rates = np.zeros(beta.shape, dtype=np.float64)
    finite = np.isfinite(beta)
    rates[finite] = np.exp(np.clip(beta[finite], -745.0, 700.0))
    return rates[:, None] * sf[None, :]


def pearson_residual_matrix(
    counts: np.ndarray,
    size_factors: np.ndarray,
    beta: np.ndarray,
    alpha: ArrayLikeAlpha,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    counts, sf = validate_inputs(counts, size_factors)
    alpha_values = _resolve_alpha(alpha, counts.shape[0])
    mu = fitted_means(beta, sf)
    variance = mu + alpha_values[:, None] * np.square(mu)
    residual = np.zeros_like(mu)
    np.divide(
        counts - mu,
        np.sqrt(variance, where=variance > 0, out=np.ones_like(variance)),
        out=residual,
        where=variance > 0,
    )
    if not np.all(np.isfinite(residual)):
        raise RuntimeError("NB Pearson residual calculation produced non-finite values")
    return residual.astype(dtype, copy=False)


def _moment_dispersion(y: np.ndarray, mu: np.ndarray) -> float:
    positive = mu > 0
    if np.count_nonzero(positive) < 2:
        return 0.0
    numerator = np.sum(
        np.square(y[positive] - mu[positive]) - y[positive])
    denominator = np.sum(np.square(mu[positive]))
    return float(max(numerator / max(denominator, 1e-300), 1e-8))


def _estimate_raw_dispersions_vectorized_serial(
    counts: np.ndarray,
    sf: np.ndarray,
    poisson_mu: np.ndarray,
    *,
    min_alpha: float,
    max_alpha: float,
    max_iterations: int = 30,
    cell_chunk_size: int = 2048,
) -> np.ndarray:
    """Profile-likelihood alpha Newton for large matrices.

    The beta nuisance parameter is refitted on every iteration.  The alpha
    Hessian uses the Schur complement of the joint beta/alpha information;
    Cox-Reid derivatives use the intercept-only Fisher information.
    """
    numerator = np.sum(np.square(counts - poisson_mu) - counts, axis=1)
    denominator = np.sum(np.square(poisson_mu), axis=1)
    moment = np.maximum(
        numerator / np.maximum(denominator, 1e-300), min_alpha)
    log_alpha = np.log(np.clip(moment, min_alpha, max_alpha))
    nonzero = counts.sum(axis=1) > 0
    active = nonzero.copy()

    for _ in range(max_iterations):
        if not np.any(active):
            break
        alpha = np.exp(log_alpha)
        beta, _ = fit_nb_intercepts(
            counts, sf, alpha, tolerance=1e-8,
            gene_block_size=min(256, max(1, counts.shape[0])),
            cell_chunk_size=8192,
        )
        rate = np.zeros_like(beta)
        finite_beta = np.isfinite(beta)
        rate[finite_beta] = np.exp(np.clip(beta[finite_beta], -745.0, 700.0))
        size = 1.0 / alpha
        score_r = np.zeros(counts.shape[0], dtype=np.float64)
        hessian_r = np.zeros(counts.shape[0], dtype=np.float64)
        cross = np.zeros(counts.shape[0], dtype=np.float64)
        beta_information = np.zeros(counts.shape[0], dtype=np.float64)
        fisher = np.zeros(counts.shape[0], dtype=np.float64)
        fisher_d1 = np.zeros(counts.shape[0], dtype=np.float64)
        fisher_d2 = np.zeros(counts.shape[0], dtype=np.float64)
        recurrence_limit = 32
        offsets = np.arange(recurrence_limit, dtype=np.float64)
        reciprocal = 1.0 / (size[:, None] + offsets[None, :])
        digamma_difference_table = np.concatenate([
            np.zeros((counts.shape[0], 1), dtype=np.float64),
            np.cumsum(reciprocal, axis=1),
        ], axis=1)
        trigamma_difference_table = np.concatenate([
            np.zeros((counts.shape[0], 1), dtype=np.float64),
            -np.cumsum(np.square(reciprocal), axis=1),
        ], axis=1)

        for start in range(0, counts.shape[1], cell_chunk_size):
            stop = min(start + cell_chunk_size, counts.shape[1])
            y = counts[:, start:stop]
            mu = rate[:, None] * sf[None, start:stop]
            r = size[:, None]
            total = r + mu
            y_integer = y.astype(np.int64, copy=False)
            lookup = np.minimum(y_integer, recurrence_limit)
            digamma_difference = np.take_along_axis(
                digamma_difference_table, lookup, axis=1)
            trigamma_difference = np.take_along_axis(
                trigamma_difference_table, lookup, axis=1)
            large_rows, large_columns = np.nonzero(
                (y_integer > recurrence_limit) | (y != y_integer))
            if len(large_rows):
                large_y = y[large_rows, large_columns]
                large_r = size[large_rows]
                digamma_difference[large_rows, large_columns] = (
                    digamma(large_y + large_r) - digamma(large_r))
                trigamma_difference[large_rows, large_columns] = (
                    polygamma(1, large_y + large_r)
                    - polygamma(1, large_r))
            score_r += np.sum(
                digamma_difference + np.log(r / total)
                + 1.0 - (r + y) / total,
                axis=1,
            )
            hessian_r += np.sum(
                trigamma_difference + 1.0 / r - 1.0 / total
                - (mu - y) / np.square(total),
                axis=1,
            )
            cross += np.sum(
                mu * (y - mu) / np.square(total), axis=1)
            denominator_beta = 1.0 + alpha[:, None] * mu
            beta_information += np.sum(
                mu * (1.0 + alpha[:, None] * y)
                / np.square(denominator_beta), axis=1)
            fisher += np.sum(mu * r / total, axis=1)
            fisher_d1 += np.sum(np.square(mu) / np.square(total), axis=1)
            fisher_d2 += np.sum(
                -2.0 * np.square(mu) / np.power(total, 3), axis=1)

        hessian_profile = hessian_r + np.divide(
            np.square(cross), beta_information,
            out=np.zeros_like(cross), where=beta_information > 0)
        score_adjusted = score_r - 0.5 * np.divide(
            fisher_d1, fisher, out=np.zeros_like(fisher_d1), where=fisher > 0)
        hessian_adjusted = hessian_profile - 0.5 * (
            np.divide(fisher_d2, fisher, out=np.zeros_like(fisher_d2),
                      where=fisher > 0)
            - np.square(np.divide(
                fisher_d1, fisher, out=np.zeros_like(fisher_d1),
                where=fisher > 0))
        )
        score_log_alpha = -size * score_adjusted
        hessian_log_alpha = (
            size * score_adjusted + np.square(size) * hessian_adjusted)
        valid = (
            active & np.isfinite(score_log_alpha)
            & np.isfinite(hessian_log_alpha)
            & (np.abs(hessian_log_alpha) > 1e-12)
        )
        step = np.zeros_like(log_alpha)
        step[valid] = np.clip(
            score_log_alpha[valid] / hessian_log_alpha[valid], -1.0, 1.0)
        log_alpha[valid] -= step[valid]
        log_alpha = np.clip(log_alpha, np.log(min_alpha), np.log(max_alpha))
        done = valid & (np.abs(step) < 1e-5)
        active[done] = False
        active[~valid] = False

    raw = np.exp(log_alpha)
    raw[~nonzero] = 0.0
    raw[(moment <= min_alpha * 1.01) & (raw < 5e-7)] = 0.0
    return raw


def _estimate_raw_dispersions_vectorized(
    counts: np.ndarray,
    sf: np.ndarray,
    poisson_mu: np.ndarray,
    *,
    min_alpha: float,
    max_alpha: float,
    max_iterations: int = 30,
    cell_chunk_size: int = 2048,
) -> np.ndarray:
    """Run independent Gene blocks concurrently before global shrinkage."""
    requested = int(os.environ.get("ST_BENCHMARK_ALPHA_THREADS", "1"))
    n_threads = min(max(1, requested), counts.shape[0])
    if n_threads == 1 or counts.shape[0] < 256:
        return _estimate_raw_dispersions_vectorized_serial(
            counts,
            sf,
            poisson_mu,
            min_alpha=min_alpha,
            max_alpha=max_alpha,
            max_iterations=max_iterations,
            cell_chunk_size=cell_chunk_size,
        )

    boundaries = np.linspace(
        0, counts.shape[0], n_threads + 1, dtype=np.int64)

    def fit_block(block: int) -> np.ndarray:
        start = int(boundaries[block])
        stop = int(boundaries[block + 1])
        return _estimate_raw_dispersions_vectorized_serial(
            counts[start:stop],
            sf,
            poisson_mu[start:stop],
            min_alpha=min_alpha,
            max_alpha=max_alpha,
            max_iterations=max_iterations,
            cell_chunk_size=cell_chunk_size,
        )

    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        blocks = tuple(executor.map(fit_block, range(n_threads)))
    return np.concatenate(blocks)


def estimate_dispersions(
    counts: np.ndarray,
    size_factors: np.ndarray,
    *,
    min_alpha: float = 1e-8,
    max_alpha: float = 100.0,
    trend_sigma: float = 2.0,
    cox_reid: bool = True,
    force_vectorized: bool = False,
) -> DispersionFit:
    counts, sf = validate_inputs(counts, size_factors)
    poisson_beta, _ = fit_nb_intercepts(counts, sf, 0.0)
    poisson_mu = fitted_means(poisson_beta, sf)
    raw = np.zeros(counts.shape[0], dtype=np.float64)

    if (force_vectorized or counts.shape[1] > 20_000) and counts.shape[0] > 1:
        raw = _estimate_raw_dispersions_vectorized(
            counts, sf, poisson_mu, min_alpha=min_alpha,
            max_alpha=max_alpha)
    else:
        for gene in range(counts.shape[0]):
            y = counts[gene]
            if np.sum(y) == 0:
                continue
            initial = _moment_dispersion(y, poisson_mu[gene])

            def objective(log_alpha: float) -> float:
                value = float(np.exp(log_alpha))
                try:
                    beta, _, _, _, _ = _fit_one_intercept(
                        y, sf, value, tolerance=1e-9, max_iterations=80,
                        cell_chunk_size=8192,
                    )
                except RuntimeError:
                    return np.inf
                mu = np.exp(np.clip(beta, -745.0, 700.0)) * sf
                objective_value = -_nb_log_likelihood(y, mu, value)
                if cox_reid:
                    information = np.sum(mu / (1.0 + value * mu))
                    objective_value += 0.5 * np.log(max(information, 1e-300))
                return objective_value

            result = minimize_scalar(
                objective,
                bounds=(np.log(min_alpha), np.log(max_alpha)),
                method="bounded",
                options={"xatol": 1e-5, "maxiter": 120},
            )
            if not result.success or not np.isfinite(result.fun):
                raise RuntimeError(f"NB dispersion fit failed for gene {gene}")
            raw[gene] = float(np.exp(result.x))
            if initial <= min_alpha and raw[gene] < 5e-7:
                raw[gene] = 0.0

    means = counts.mean(axis=1)
    valid = (means > 0) & (raw > 0) & np.isfinite(raw)
    trend = np.zeros_like(raw)
    if np.count_nonzero(valid) >= 2:
        valid_indices = np.flatnonzero(valid)
        order = valid_indices[np.argsort(np.log1p(means[valid_indices]))]
        smooth = gaussian_filter1d(
            np.log(np.maximum(raw[order], min_alpha)),
            sigma=max(float(trend_sigma), 0.5), mode="nearest",
        )
        trend[order] = np.exp(smooth)
        trend[valid] = np.interp(
            np.log1p(means[valid]),
            np.log1p(means[order]), trend[order],
        )
    elif np.count_nonzero(valid) == 1:
        trend[valid] = raw[valid]
    poisson = (~valid) | (raw <= 5e-7)
    shrunken = np.where(valid, trend, 0.0)
    return DispersionFit(
        raw=raw, trend=trend, shrunken=shrunken, poisson=poisson)


def stratified_size_factor_sample(
    size_factors: np.ndarray,
    *,
    max_cells: int = DEFAULT_ALPHA_SAMPLE_CELLS,
    seed: int = 42,
) -> np.ndarray:
    """Select at most ``max_cells`` cells across the size-factor ranking.

    The sorted size-factor ranks are split into exactly ``max_cells``
    contiguous strata and one cell is sampled from each stratum.  This keeps
    the full library-size range represented while making the selection fully
    reproducible.
    """
    sf = np.asarray(size_factors, dtype=np.float64)
    if sf.ndim != 1 or sf.size == 0:
        raise ValueError("size_factors must be a non-empty vector")
    if not np.all(np.isfinite(sf)) or np.any(sf <= 0):
        raise ValueError("size_factors must be finite and strictly positive")
    if max_cells <= 0:
        raise ValueError("max_cells must be positive")
    if sf.size <= max_cells:
        return np.arange(sf.size, dtype=np.int64)

    order = np.argsort(sf, kind="stable")
    edges = np.linspace(0, sf.size, max_cells + 1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    sampled = np.empty(max_cells, dtype=np.int64)
    for stratum in range(max_cells):
        start = int(edges[stratum])
        stop = int(edges[stratum + 1])
        sampled[stratum] = order[rng.integers(start, stop)]
    return np.sort(sampled)


def estimate_stratified_dispersions(
    counts: np.ndarray,
    size_factors: np.ndarray,
    *,
    max_cells: int = DEFAULT_ALPHA_SAMPLE_CELLS,
    seed: int = 42,
) -> DispersionFit:
    """Estimate per-gene alpha on a deterministic size-factor sample."""
    if np.ndim(counts) != 2:
        raise ValueError("counts must be a two-dimensional genes-by-cells matrix")
    sf = np.asarray(size_factors, dtype=np.float64)
    if sf.shape != (counts.shape[1],):
        raise ValueError("size_factors must have one value per cell")
    indices = stratified_size_factor_sample(
        sf, max_cells=max_cells, seed=seed)
    sampled_counts = np.asarray(counts[:, indices], dtype=np.float64)
    sampled_sf = sf[indices]
    return estimate_dispersions(
        sampled_counts, sampled_sf, force_vectorized=True)


def fit_pearson_residuals(
    counts: np.ndarray,
    size_factors: np.ndarray,
    alpha: Union[ArrayLikeAlpha, bool],
    *,
    tolerance: float = 1e-10,
    gene_block_size: int = 256,
    cell_chunk_size: int = 8192,
) -> NBResidualFit:
    counts, sf = validate_inputs(counts, size_factors)
    dispersion: Optional[DispersionFit] = None
    if isinstance(alpha, (bool, np.bool_)) and bool(alpha):
        dispersion = estimate_stratified_dispersions(counts, sf)
        alpha_values = dispersion.shrunken
    else:
        alpha_values = _resolve_alpha(alpha, counts.shape[0])
    beta, diagnostics = fit_nb_intercepts(
        counts, sf, alpha_values, tolerance=tolerance,
        gene_block_size=gene_block_size,
        cell_chunk_size=cell_chunk_size,
    )
    residuals = pearson_residual_matrix(
        counts, sf, beta, alpha_values, dtype=np.float32)
    return NBResidualFit(
        residuals=residuals,
        beta=beta,
        alpha=alpha_values,
        diagnostics=diagnostics,
        dispersion=dispersion,
    )
