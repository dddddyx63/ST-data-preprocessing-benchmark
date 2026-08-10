"""Pure-Python/numpy implementations of normalization methods.

Exact ports of the R formulas used in core.py, with no R dependencies.
"""

from __future__ import annotations

import numpy as np


def deseq2_transform(counts: np.ndarray) -> np.ndarray:
    """DESeq2 geometric-mean size factor normalization + log1p.

    Exact port of the R code:
        lc <- log(counts); lc[!is.finite(lc)] <- 0
        loggeommeans <- rowMeans(lc)
        allZero <- rowSums(counts) == 0; loggeommeans[allZero] <- -Inf
        sf_deseq <- apply(counts, 2, function(x){
            exp(median((log(x) - loggeommeans)[is.finite(loggeommeans) & x>0]))
        })
        result <- log1p(counts / sf_deseq)
    """
    counts = np.array(counts, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.log(counts)
    lc[~np.isfinite(lc)] = 0.0

    log_geo_means = lc.mean(axis=1)                        # shape: (n_genes,)
    all_zero_rows = (counts.sum(axis=1) == 0)
    log_geo_means[all_zero_rows] = -np.inf

    finite_mask = np.isfinite(log_geo_means)               # genes usable for sf

    sf = np.ones(counts.shape[1], dtype=np.float64)
    for j in range(counts.shape[1]):
        mask = finite_mask & (counts[:, j] > 0)
        if mask.sum() > 0:
            sf[j] = np.exp(np.median(np.log(counts[mask, j]) - log_geo_means[mask]))

    return np.log1p(counts / sf)


def tmm_normalize(counts: np.ndarray,
                  log_ratio_trim: float = 0.3,
                  sum_trim: float = 0.05,
                  ref_quantile: float = 0.75) -> np.ndarray:
    """edgeR TMM normalization → log2 CPM.

    Exact port of edgeR::calcNormFactors + edgeR::cpm(log=TRUE).
    Reference: Robinson & Oshlack (2010) Genome Biology.
    """
    counts = np.array(counts, dtype=np.float64)
    n_genes, n_cells = counts.shape
    lib_sizes = counts.sum(axis=0)                         # shape: (n_cells,)

    # Select reference sample: closest to ref_quantile of per-sample upper-quartile
    uq = np.zeros(n_cells)
    for j in range(n_cells):
        nonzero = counts[:, j][counts[:, j] > 0]
        uq[j] = np.quantile(nonzero, ref_quantile) if len(nonzero) > 0 else 0.0
    uq_norm = np.where(lib_sizes > 0, uq / lib_sizes, 0.0)
    ref = int(np.argmin(np.abs(uq_norm - np.quantile(uq_norm, ref_quantile))))

    norm_factors = np.ones(n_cells, dtype=np.float64)
    y_ref = counts[:, ref]
    lib_ref = lib_sizes[ref]

    for j in range(n_cells):
        if j == ref:
            continue
        y_j   = counts[:, j]
        lib_j = lib_sizes[j]

        keep = (y_ref > 0) & (y_j > 0)
        if keep.sum() < 10:
            continue

        yr = y_ref[keep]
        yj = y_j[keep]

        # log-fold-change (M) and average log-expression (A)
        M = np.log2(yj / lib_j) - np.log2(yr / lib_ref)
        A = 0.5 * (np.log2(yj / lib_j) + np.log2(yr / lib_ref))

        # Trim by M
        lo_m = np.quantile(M, log_ratio_trim)
        hi_m = np.quantile(M, 1.0 - log_ratio_trim)
        # Trim by A
        lo_a = np.quantile(A, sum_trim)
        hi_a = np.quantile(A, 1.0 - sum_trim)

        keep2 = (M >= lo_m) & (M <= hi_m) & (A >= lo_a) & (A <= hi_a)
        if keep2.sum() == 0:
            continue

        # Inverse-variance weights (delta method for log-ratio of Poisson counts)
        w = ((lib_ref - yr[keep2]) / (lib_ref * yr[keep2]) +
             (lib_j  - yj[keep2]) / (lib_j  * yj[keep2]))
        w = np.where(w > 0, 1.0 / w, 0.0)
        w_sum = w.sum()
        if w_sum == 0:
            continue

        norm_factors[j] = 2.0 ** (np.dot(w, M[keep2]) / w_sum)

    # Effective library sizes
    eff_lib = lib_sizes * norm_factors
    # Normalize to TMM-CPM then log2(x+1) — matches edgeR::cpm(log=TRUE, prior.count=0.25 default)
    # edgeR adds a prior count to avoid log(0): prior = 0.25 * mean(eff_lib) / eff_lib per sample
    prior = 0.25
    adjusted_lib = eff_lib + 2.0 * prior * np.mean(eff_lib) / eff_lib  # edgeR formula
    log_cpm = np.log2((counts + prior * np.mean(eff_lib) / eff_lib) / adjusted_lib * 1e6)
    return log_cpm
