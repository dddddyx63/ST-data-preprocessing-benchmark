"""
Pure-Python port of transformGamPoi + glmGamPoi transform functions.

Implemented transforms (all operating on counts matrix shape (n_genes, n_cells)):
  shifted_log_transform    — (1/√α) * log1p(4α * y/sf)
  acosh_transform          — (1/√α) * arccosh(2α * y/sf + 1);  α≈0 → 2√(y/sf)
  pearson_residuals        — (y - μ) / √(μ + μ²θ),  μ from NB GLM offset model
  analytic_pearson_residuals — same formula, μ from outer-product approximation
  randomized_quantile_residuals — qnorm(Uniform(NB_CDF(y-1), NB_CDF(y)))

Overdispersion estimation (α=True branch):
  _estimate_size_factors   — normed_sum: colSums / geometric_mean(colSums)
  _estimate_overdispersion — moment init → per-gene NB MLE (Newton on log θ)
  _loc_median_fit          — local weighted-median trend (mirrors glmGamPoi)
  _variance_prior          — empirical-Bayes F-prior shrinkage + natural-spline
                             abundance trend (mirrors glmGamPoi::variance_prior)
  _overdispersion_shrinkage — full shrinkage pipeline (mirrors glmGamPoi)

References:
  Ahlmann-Eltze & Huber (2023) Nature Methods — transformGamPoi paper
  The implementation follows the public glmGamPoi R algorithms.
"""

from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
from scipy import stats, optimize, interpolate


# ---------------------------------------------------------------------------
# Size factor estimation  (mirrors transformGamPoi::.handle_size_factors)
# ---------------------------------------------------------------------------

def _estimate_size_factors(counts: np.ndarray) -> np.ndarray:
    """
    'normed_sum': colSums / geometric_mean(colSums).
    Matches transformGamPoi default size_factors=TRUE.
    """
    col_sums = counts.sum(axis=0).astype(np.float64)  # (n_cells,)
    col_sums = np.maximum(col_sums, 1e-9)
    geo_mean = np.exp(np.mean(np.log(col_sums)))
    sf = col_sums / geo_mean
    return sf


# ---------------------------------------------------------------------------
# Overdispersion estimation  (mirrors glmGamPoi overdispersion.R)
# ---------------------------------------------------------------------------

def _moment_estimate(counts: np.ndarray, sf: np.ndarray) -> np.ndarray:
    """
    estimate_dispersions_by_moment:
      xim = 1 / mean(sf)           (mean of offsets exp(log sf))
      alpha = (Var_i - xim * Mean_i) / Mean_i^2
    Clamp negatives to 0.
    """
    xim = 1.0 / np.mean(sf)
    row_mean = counts.mean(axis=1)                          # (n_genes,)
    row_var  = counts.var(axis=1, ddof=0)                  # biased var
    alpha_moment = (row_var - xim * row_mean) / np.maximum(row_mean**2, 1e-300)
    return np.where(np.isfinite(alpha_moment) & (alpha_moment > 0), alpha_moment, 0.0)


def _nb_negloglik(log_theta: float, y: np.ndarray, mu: np.ndarray,
                   cox_reid: bool = True) -> float:
    """
    Negative NB Cox-Reid adjusted profile log-likelihood w.r.t. log_theta.
    cox_reid=True adds 0.5*log(|X'WX|) for intercept-only model (mirrors glmGamPoi default).
    """
    from scipy.special import gammaln
    theta = float(np.exp(log_theta))
    if theta < 1e-16:
        ll = float(np.sum(y * np.log(np.maximum(mu, 1e-300)) - mu))
    else:
        size = 1.0 / theta
        ll = float(
            np.sum(gammaln(y + size))
            - len(y) * gammaln(size)
            + np.sum(size * np.log(size / (size + mu)))
            + np.sum(y * np.log(np.maximum(mu, 1e-300) / (size + mu)))
        )
    if cox_reid and theta > 1e-16:
        # For intercept-only NB GLM: X'WX = scalar = sum(W_i)
        # W_i = mu_i / (1 + mu_i * theta)   (NB GLM weight)
        W = mu / (1.0 + mu * theta)
        cr_adj = 0.5 * float(np.log(np.maximum(W.sum(), 1e-300)))
        ll += cr_adj
    return float(-ll)


def _nb_mle_one_gene(y: np.ndarray,
                      mu: np.ndarray,
                      alpha_init: float) -> float:
    """
    NB MLE for one gene via bounded 1-D optimisation on log(alpha).
    Returns alpha (overdispersion = 1/size).
    """
    if np.all(y == 0):
        return 0.0

    mu = np.where(mu <= 0, 1e-6, mu)

    # Run bounded optimisation unconditionally; return 0 only if the
    # boundary (alpha=1e-16) is as good as the interior minimum.
    result = optimize.minimize_scalar(
        _nb_negloglik,
        args=(y, mu),
        bounds=(np.log(1e-16), np.log(1e16)),
        method='bounded',
        options={'xatol': 1e-4, 'maxiter': 200},
    )
    nll_boundary = _nb_negloglik(np.log(1e-16), y, mu)
    if result.fun >= nll_boundary - 1e-6:
        return 0.0
    return float(np.exp(result.x))


def _estimate_overdispersion_mle(counts: np.ndarray,
                                   mu: np.ndarray,
                                   alpha_init: np.ndarray) -> np.ndarray:
    """
    Per-gene NB MLE for overdispersion.  Vectorised over genes.
    counts, mu: (n_genes, n_cells)
    alpha_init: (n_genes,) rough starting values
    Returns: (n_genes,) estimated overdispersions
    """
    n_genes = counts.shape[0]
    alpha_mle = np.zeros(n_genes)
    for i in range(n_genes):
        alpha_mle[i] = _nb_mle_one_gene(counts[i], mu[i], alpha_init[i])
    return alpha_mle


# ---------------------------------------------------------------------------
# loc_median_fit  (mirrors glmGamPoi::loc_median_fit)
# ---------------------------------------------------------------------------

def _loc_median_fit(x: np.ndarray,
                     y: np.ndarray,
                     fraction: float = 0.1) -> np.ndarray:
    """
    Local weighted-median trend fit.
    x: gene means (n_genes,)
    y: overdispersion estimates (n_genes,)
    Returns: trend values at each x position (n_genes,).
    """
    n = len(x)
    if n == 0:
        return np.array([])

    npoints = max(1, min(n, round(n * fraction)))
    half = npoints // 2

    order = np.argsort(x)
    y_ord = y[order]

    start = half
    end   = n - half   # exclusive upper bound in 0-indexed

    # Gaussian weights over the window
    gauss_w = stats.norm.pdf(np.linspace(-3, 3, 2 * half + 1))
    gauss_w /= gauss_w.sum()

    res = np.empty(n)

    if end <= start:
        # Too few points for a window — use single weighted median
        all_w = stats.norm.pdf(np.linspace(-3, 3, n))
        all_w /= all_w.sum()
        wm = _weighted_median(y_ord, all_w)
        return np.full(n, wm)

    # Fill interior
    for idx in range(start, end):
        window = y_ord[idx - half: idx + half + 1]
        res[idx] = _weighted_median(window, gauss_w)

    # Fill boundary regions with nearest interior value
    res[:start] = res[start]
    res[end:]   = res[end - 1]

    # Un-sort: map back to original x order
    inv_order = np.argsort(order)
    return res[inv_order]


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median (no interpolation, mirrors matrixStats::weightedMedian)."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    cum /= cum[-1]
    idx = np.searchsorted(cum, 0.5)
    idx = min(idx, len(v) - 1)
    return float(v[idx])


# ---------------------------------------------------------------------------
# variance_prior  (mirrors glmGamPoi::variance_prior)
# ---------------------------------------------------------------------------

def _variance_prior(s2: np.ndarray,
                     df: Union[float, np.ndarray],
                     covariate: Optional[np.ndarray] = None,
                     abundance_trend: Optional[bool] = None
                     ) -> dict:
    """
    Empirical-Bayes F-prior variance shrinkage (Smyth 2004).
    s2: quasi-likelihood dispersion estimates (n_genes,)
    df: degrees of freedom (scalar or n_genes,)
    Returns dict with variance0, df0, var_post.
    """
    valid = np.isfinite(s2) & (s2 > 0)
    s2_sub = s2[valid]

    if len(s2_sub) == 0:
        return dict(variance0=np.full(len(s2), np.nan), df0=np.nan,
                    var_post=s2.copy())

    if np.all(s2_sub == 1.0):
        return dict(variance0=np.ones(len(s2)), df0=np.inf,
                    var_post=s2.copy())

    df_scalar = float(np.mean(df)) if not np.isscalar(df) else float(df)

    def neg_loglik(par):
        log_v0, log_df0_inv = par
        v0  = np.exp(log_v0)
        df0 = np.exp(log_df0_inv)
        # F-distribution log-density: df(s2/v0, df1=df, df2=df0) - log(v0)
        ratio = s2_sub / v0
        ll = np.sum(stats.f.logpdf(ratio, dfn=df_scalar, dfd=df0) - log_v0)
        return -ll

    res0 = optimize.minimize(neg_loglik, x0=[0.0, 0.0],
                              method='Nelder-Mead',
                              options={'maxiter': 5000, 'xatol': 1e-5, 'fatol': 1e-5})
    v0_scalar = float(np.exp(res0.x[0]))
    df0       = float(np.exp(res0.x[1]))

    variance0 = np.full(len(s2_sub), v0_scalar)

    # Optional abundance trend via natural spline (≥10 obs, covariate provided)
    do_trend = (
        covariate is not None
        and abundance_trend is not False
        and len(s2_sub) >= 10
        and np.sum(covariate[valid] > 1e-8) >= 10
    )
    if do_trend:
        cov_sub = covariate[valid]
        log_cov = np.log(np.maximum(cov_sub, 1e-300))
        nz = cov_sub > 1e-8
        ra = log_cov[nz].min(), log_cov[nz].max()
        knots = [ra[0] + (ra[1]-ra[0])/3, ra[0] + 2*(ra[1]-ra[0])/3]
        try:
            from patsy import dmatrix   # natural splines
            design_str = f"bs(log_cov[nz], df=4, knots={knots}, include_intercept=True)"
            design = np.array(dmatrix(
                "bs(x, df=4, knots=knots, include_intercept=True)",
                {"x": log_cov[nz], "knots": knots}
            ))
            # init with OLS on log(s2)
            init_beta, _, _, _ = np.linalg.lstsq(design, np.log(s2_sub[nz]), rcond=None)

            def neg_loglik_trend(par):
                betas = par[:4]
                df0_t = np.exp(par[4])
                v0_t = np.exp(design @ betas)
                ll = np.sum(stats.f.logpdf(s2_sub[nz]/v0_t, dfn=df_scalar, dfd=df0_t)
                            - np.log(v0_t))
                return -ll

            res1 = optimize.minimize(neg_loglik_trend,
                                      x0=np.append(init_beta, 0.0),
                                      method='Nelder-Mead',
                                      options={'maxiter': 5000})
            variance0[nz] = np.exp(design @ res1.x[:4])
            df0 = float(np.exp(res1.x[4]))
        except Exception:
            pass   # fall back to scalar variance0

    var_post_sub = (df0 * variance0 + df_scalar * s2_sub) / (df0 + df_scalar)
    var_post = np.full(len(s2), np.nan)
    var_post[valid] = var_post_sub

    # Return variance0 in full-length form
    v0_full = np.full(len(s2), np.nan)
    v0_full[valid] = variance0

    return dict(variance0=v0_full, df0=df0, var_post=var_post)


# ---------------------------------------------------------------------------
# overdispersion_shrinkage  (mirrors glmGamPoi::overdispersion_shrinkage)
# ---------------------------------------------------------------------------

def _overdispersion_shrinkage(disp_est: np.ndarray,
                               gene_means: np.ndarray,
                               df: float,
                               npoints: Optional[int] = None) -> dict:
    """
    Full shrinkage pipeline:
      1. loc_median_fit → dispersion_trend
      2. ql_disp = (1 + mu*alpha_mle) / (1 + mu*trend)
      3. variance_prior → shrinkage
    Returns dict with dispersion_trend and shrunken estimates.
    """
    n = len(disp_est)
    valid = np.isfinite(disp_est) & np.isfinite(gene_means)

    fraction = 0.1
    if npoints is not None:
        fraction = npoints / max(n, 1)

    trend = np.full(n, np.nan)
    trend[valid] = _loc_median_fit(
        gene_means[valid],
        disp_est[valid],
        fraction=fraction,
    )
    trend = np.maximum(trend, 0.0)

    denom = 1.0 + gene_means * trend
    denom = np.where(denom <= 0, 1e-300, denom)
    ql_disp = (1.0 + gene_means * disp_est) / denom
    ql_disp = np.where(ql_disp <= 0, 1e-6, ql_disp)

    # abundance_trend only when ≥100 genes
    do_abundance = (np.sum(valid) >= 100)
    var_pr = _variance_prior(ql_disp, df=df,
                              covariate=gene_means,
                              abundance_trend=do_abundance)

    return dict(
        dispersion_trend   = trend,
        ql_disp_estimate   = ql_disp,
        ql_disp_trend      = var_pr['variance0'],
        ql_disp_shrunken   = var_pr['var_post'],
        ql_df0             = var_pr['df0'],
    )


# ---------------------------------------------------------------------------
# Full overdispersion estimation pipeline (alpha=True)
# ---------------------------------------------------------------------------

def estimate_overdispersion(counts: np.ndarray,
                             sf: np.ndarray) -> np.ndarray:
    """
    Full glmGamPoi-equivalent overdispersion estimation:
      1. Moment estimate (rough init)
      2. NB MLE per gene (no Cox-Reid adj for intercept-only model)
      3. overdispersion_shrinkage → return dispersion_trend

    counts: (n_genes, n_cells)
    sf:     (n_cells,)
    Returns: (n_genes,) shrinkage dispersion trend (what R uses for transforms)
    """
    n_genes, n_cells = counts.shape

    # --- offset model: mu_ij = exp(beta0_i) * sf_j
    # beta0_i = log(mean count_i / mean(sf))
    row_means = counts.mean(axis=1)                    # (n_genes,)
    sf_mean   = sf.mean()
    beta0     = np.log(np.maximum(row_means / sf_mean, 1e-300))  # (n_genes,)
    mu        = np.exp(beta0)[:, np.newaxis] * sf[np.newaxis, :]  # (n_genes, n_cells)

    # --- moment estimate
    alpha_rough = _moment_estimate(counts, sf)         # (n_genes,)

    # --- MLE
    alpha_mle = _estimate_overdispersion_mle(counts, mu, alpha_rough)  # (n_genes,)

    # --- shrinkage
    gene_means = row_means
    df_val = float(n_cells - 1)
    npoints = max(int(0.1 * n_genes), 100)
    shrink = _overdispersion_shrinkage(alpha_mle, gene_means,
                                        df=df_val, npoints=npoints)
    trend = shrink['dispersion_trend']
    trend = np.where(np.isfinite(trend), trend, alpha_mle)
    trend = np.maximum(trend, 0.0)
    return trend


# ---------------------------------------------------------------------------
# 1. shifted_log_transform
# ---------------------------------------------------------------------------

def shifted_log_transform(counts: np.ndarray,
                           sf: Optional[np.ndarray] = None,
                           overdispersion: Union[float, bool, np.ndarray] = 0.05,
                           pseudo_count: Optional[float] = None,
                           minimum_overdispersion: float = 0.001
                           ) -> np.ndarray:
    """
    output = (1/√α) * log1p(4α * y/sf)

    When overdispersion is True: per-gene NB MLE + empirical-Bayes shrinkage.
    When overdispersion is False/0: α = minimum_overdispersion (same as R).
    When pseudo_count is given (and overdispersion is not True):
        α = 1/(4*pseudo_count)   [R default: pseudo_count=1/(4*overdispersion)]
    """
    counts = np.asarray(counts, dtype=np.float64)
    if sf is None:
        sf = _estimate_size_factors(counts)
    sf = np.asarray(sf, dtype=np.float64)

    # Normalised counts
    norm = counts / sf[np.newaxis, :]  # (n_genes, n_cells)

    # Resolve alpha
    if isinstance(overdispersion, bool) and overdispersion:
        alpha = estimate_overdispersion(counts, sf)            # (n_genes,) array
    else:
        if pseudo_count is not None:
            alpha = np.full(counts.shape[0], 1.0 / (4.0 * pseudo_count))
        else:
            alpha = np.broadcast_to(
                np.asarray(overdispersion, dtype=np.float64),
                (counts.shape[0],)
            ).copy()
        alpha = np.maximum(alpha, minimum_overdispersion)

    alpha = np.asarray(alpha, dtype=np.float64)
    alpha = np.maximum(alpha, minimum_overdispersion)  # floor always applied

    # Broadcast alpha: (n_genes,) → (n_genes, 1)
    a = alpha[:, np.newaxis]
    result = (1.0 / np.sqrt(a)) * np.log1p(4.0 * a * norm)
    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. acosh_transform
# ---------------------------------------------------------------------------

_NEAR_ZERO_TOL = np.sqrt(np.finfo(float).eps)   # ~1.49e-8, matches R .near()

def acosh_transform(counts: np.ndarray,
                     sf: Optional[np.ndarray] = None,
                     overdispersion: Union[float, bool, np.ndarray] = 0.05,
                     ) -> np.ndarray:
    """
    output = (1/√α) * arccosh(2α * y/sf + 1)
    α ≈ 0 → 2 * sqrt(y/sf)   (Anscombe limit, matches R exactly)

    When overdispersion is True: per-gene NB MLE + shrinkage.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if sf is None:
        sf = _estimate_size_factors(counts)
    sf = np.asarray(sf, dtype=np.float64)

    norm = counts / sf[np.newaxis, :]

    if isinstance(overdispersion, bool) and overdispersion:
        alpha = estimate_overdispersion(counts, sf)
    else:
        alpha = np.broadcast_to(
            np.asarray(overdispersion, dtype=np.float64),
            (counts.shape[0],)
        ).copy()

    alpha = np.asarray(alpha, dtype=np.float64)
    near_zero = np.abs(alpha) < _NEAR_ZERO_TOL    # (n_genes,)

    result = np.empty_like(norm)
    if np.all(near_zero):
        result[:] = 2.0 * np.sqrt(norm)
    elif not np.any(near_zero):
        a = alpha[:, np.newaxis]
        result[:] = (1.0 / np.sqrt(a)) * np.arccosh(
            np.maximum(2.0 * a * norm + 1.0, 1.0))
    else:
        # Mixed: acosh for non-zero genes, sqrt for near-zero genes
        nz_idx = np.where(~near_zero)[0]
        z_idx  = np.where(near_zero)[0]
        a = alpha[nz_idx, np.newaxis]
        result[nz_idx] = (1.0 / np.sqrt(a)) * np.arccosh(
            np.maximum(2.0 * a * norm[nz_idx] + 1.0, 1.0))
        result[z_idx]  = 2.0 * np.sqrt(norm[z_idx])

    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. analytic_pearson_residuals
# ---------------------------------------------------------------------------

def analytic_pearson_residuals(counts: np.ndarray,
                                sf: Optional[np.ndarray] = None,
                                overdispersion: Union[float, bool] = 0.05,
                                clipping: Union[bool, float] = False,
                                ) -> np.ndarray:
    """
    Analytic (no-GLM) Pearson residuals (Lause et al. 2021):
      Mu = outer(rowSums, sf / sum(sf))
      residual = (y - Mu) / sqrt(Mu + Mu^2 * theta)

    overdispersion=True  → theta = 0.01  (hardcoded in R, not estimated!)
    overdispersion=False → theta = 0
    overdispersion=k     → theta = k
    """
    counts = np.asarray(counts, dtype=np.float64)
    if sf is None:
        sf = _estimate_size_factors(counts)
    sf = np.asarray(sf, dtype=np.float64)

    # Resolve theta
    if isinstance(overdispersion, bool):
        theta = 0.01 if overdispersion else 0.0
    else:
        theta = float(overdispersion)

    sf_norm = sf / sf.sum()                             # (n_cells,)
    row_sums = counts.sum(axis=1, keepdims=True)        # (n_genes, 1)
    Mu = row_sums * sf_norm[np.newaxis, :]              # (n_genes, n_cells)
    Mu = np.maximum(Mu, 1e-300)

    resid = (counts - Mu) / np.sqrt(Mu + Mu**2 * theta)

    # Clipping
    resid = _clip(resid, clipping)
    return resid.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. pearson_residuals  (GLM-based)
# ---------------------------------------------------------------------------

def pearson_residuals(counts: np.ndarray,
                       sf: Optional[np.ndarray] = None,
                       overdispersion: Union[float, bool, np.ndarray] = 0.05,
                       clipping: Union[bool, float] = False,
                       overdispersion_shrinkage: bool = True,
                       ) -> np.ndarray:
    """
    GLM-based Pearson residuals:
      μ_ij = exp(β0_i) * sf_j   (offset model, β0 estimated per gene)
      residual = (y - μ) / sqrt(μ + μ^2 * θ)

    When overdispersion=True + overdispersion_shrinkage=True:
      uses shrinkage dispersion trend (mirrors R exactly).
    """
    counts = np.asarray(counts, dtype=np.float64)
    if sf is None:
        sf = _estimate_size_factors(counts)
    sf = np.asarray(sf, dtype=np.float64)

    # --- Estimate mu from offset model
    # beta0_i = log( sum_j y_ij / sum_j sf_j )  (MLE for intercept-only NB with offset)
    row_sums = counts.sum(axis=1)
    sf_sum   = sf.sum()
    beta0    = np.log(np.maximum(row_sums / sf_sum, 1e-300))  # (n_genes,)
    mu       = np.exp(beta0)[:, np.newaxis] * sf[np.newaxis, :]  # (n_genes, n_cells)

    # --- Resolve theta
    if isinstance(overdispersion, bool) and overdispersion:
        # Full pipeline: MLE + shrinkage
        alpha_rough = _moment_estimate(counts, sf)
        alpha_mle   = _estimate_overdispersion_mle(counts, mu, alpha_rough)
        if overdispersion_shrinkage:
            gene_means = mu.mean(axis=1)
            df_val = float(counts.shape[1] - 1)
            npoints = max(int(0.1 * counts.shape[0]), 100)
            shrink = _overdispersion_shrinkage(alpha_mle, gene_means,
                                               df=df_val, npoints=npoints)
            theta = np.maximum(shrink['dispersion_trend'], 0.0)  # (n_genes,)
        else:
            theta = alpha_mle
    else:
        theta = np.broadcast_to(
            np.asarray(overdispersion, dtype=np.float64),
            (counts.shape[0],)
        ).copy()

    theta = np.asarray(theta, dtype=np.float64)

    # residual = (y - mu) / sqrt(mu + mu^2 * theta)
    t = theta[:, np.newaxis]
    denom = np.sqrt(np.maximum(mu + mu**2 * t, 1e-300))
    resid = (counts - mu) / denom

    resid = _clip(resid, clipping)
    return resid.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. randomized_quantile_residuals
# ---------------------------------------------------------------------------

def randomized_quantile_residuals(counts: np.ndarray,
                                   sf: Optional[np.ndarray] = None,
                                   overdispersion: Union[float, bool, np.ndarray] = 0.05,
                                   overdispersion_shrinkage: bool = True,
                                   seed: int = 0,
                                   ) -> np.ndarray:
    """
    Randomized quantile residuals (Dunn & Smyth 1996):
      a = NB_CDF(y-1; mu, 1/theta)
      b = NB_CDF(y  ; mu, 1/theta)
      u ~ Uniform(min(a,b), max(a,b))
      residual = qnorm(u)

    Inf handling: sample on log-scale with appropriate tail (mirrors R qres.gampoi).

    NB parameterisation in scipy: n=1/theta, p=n/(n+mu).
    """
    counts = np.asarray(counts, dtype=np.float64)
    if sf is None:
        sf = _estimate_size_factors(counts)
    sf = np.asarray(sf, dtype=np.float64)

    # --- mu from offset model (same as pearson_residuals)
    row_sums = counts.sum(axis=1)
    sf_sum   = sf.sum()
    beta0    = np.log(np.maximum(row_sums / sf_sum, 1e-300))
    mu       = np.exp(beta0)[:, np.newaxis] * sf[np.newaxis, :]

    # --- theta
    if isinstance(overdispersion, bool) and overdispersion:
        alpha_rough = _moment_estimate(counts, sf)
        alpha_mle   = _estimate_overdispersion_mle(counts, mu, alpha_rough)
        if overdispersion_shrinkage:
            gene_means = mu.mean(axis=1)
            df_val = float(counts.shape[1] - 1)
            npoints = max(int(0.1 * counts.shape[0]), 100)
            shrink = _overdispersion_shrinkage(alpha_mle, gene_means,
                                               df=df_val, npoints=npoints)
            theta = np.maximum(shrink['dispersion_trend'], 0.0)
        else:
            theta = alpha_mle
    else:
        theta = np.broadcast_to(
            np.asarray(overdispersion, dtype=np.float64),
            (counts.shape[0],)
        ).copy()

    theta = np.asarray(theta, dtype=np.float64)

    rng = np.random.default_rng(seed)
    result = np.empty_like(mu)

    # Vectorised per-gene (cells are the inner dimension)
    for i in range(counts.shape[0]):
        y_i   = counts[i]
        mu_i  = mu[i]
        th    = float(theta[i])

        if th <= 0 or not np.isfinite(th):
            # Poisson limit
            a = stats.poisson.cdf(y_i - 1, mu=mu_i)
            b = stats.poisson.cdf(y_i,     mu=mu_i)
        else:
            size_i = 1.0 / th
            # scipy NB: n=size, p=size/(size+mu)
            p_i  = size_i / (size_i + mu_i)
            a = stats.nbinom.cdf(y_i - 1, n=size_i, p=p_i)
            b = stats.nbinom.cdf(y_i,     n=size_i, p=p_i)

        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        u  = rng.uniform(lo, hi)

        # Clamp u away from 0/1 to avoid ±Inf
        u_safe = np.clip(u, 1e-300, 1 - 1e-16)
        res_i = stats.norm.ppf(u_safe)

        # Handle remaining Inf values (very extreme cases) on log scale
        # (mirrors R qres.gampoi inf handling)
        inf_mask = ~np.isfinite(res_i)
        if inf_mask.any():
            lower_tail = mu_i[inf_mask] > y_i[inf_mask]
            if th <= 0:
                a_alt = stats.poisson.logpmf(y_i[inf_mask] - 1, mu=mu_i[inf_mask])
                b_alt = stats.poisson.logpmf(y_i[inf_mask],     mu=mu_i[inf_mask])
            else:
                size_i_s = 1.0 / th
                p_alt = size_i_s / (size_i_s + mu_i[inf_mask])
                a_alt = stats.nbinom.logcdf(y_i[inf_mask] - 1, n=size_i_s, p=p_alt)
                b_alt = stats.nbinom.logcdf(y_i[inf_mask],     n=size_i_s, p=p_alt)
                # flip tail for lower.tail=FALSE
                flip = ~lower_tail
                if flip.any():
                    a_alt[flip] = np.log1p(-np.exp(a_alt[flip]))
                    b_alt[flip] = np.log1p(-np.exp(b_alt[flip]))
            lo_alt = np.minimum(a_alt, b_alt)
            hi_alt = np.maximum(a_alt, b_alt)
            u_alt  = rng.uniform(lo_alt, hi_alt)
            u_alt_safe = np.clip(u_alt, -700, -1e-10)   # log-scale
            res_i[inf_mask] = stats.norm.ppf(
                np.exp(u_alt_safe) * np.where(lower_tail, 1, -1) + np.where(lower_tail, 0, 1)
            )

        result[i] = res_i

    # NA rows → 0  (mirrors R rand_quantile_fnc rowAnyMissings → 0)
    na_rows = ~np.all(np.isfinite(result), axis=1)
    result[na_rows] = 0.0

    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# Clipping helper
# ---------------------------------------------------------------------------

def _clip(resid: np.ndarray,
          clipping: Union[bool, float]) -> np.ndarray:
    """mirrors transformGamPoi::clip_residuals"""
    if isinstance(clipping, bool) and not clipping:
        return resid
    if isinstance(clipping, bool) and clipping:
        clip_val = float(np.sqrt(resid.shape[1]))
    else:
        clip_val = float(clipping)
    return np.clip(resid, -clip_val, clip_val)
