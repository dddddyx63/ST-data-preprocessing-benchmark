"""Pure Python/NumPy helpers — no R dependency."""

from __future__ import annotations
from typing import Optional, List
import numpy as np


def z_score_rows(x: np.ndarray, center: bool = True, scale: bool = True, max_value: float = 10) -> np.ndarray:
    if center:
        x = x - np.mean(x, axis=1, keepdims=True)
    if scale:
        std = np.std(x, axis=1, keepdims=True)
        std[std == 0] = 1.0  # constant genes: keep as-is instead of NaN
        x = x / std
    if max_value is not None:
        x = np.clip(x, -max_value, max_value)
    return x


def select_hvg(x: np.ndarray, counts: np.ndarray, prob: float = 0.2) -> np.ndarray:
    n = int(counts.shape[0] * prob)
    row_var = np.var(x, axis=1)
    top_n_indices = np.argsort(row_var)[::-1][:n]
    return x[top_n_indices, :]


def hvg_indices(counts: np.ndarray, prob: float = 0.2) -> List[int]:
    """Return row indices of top HVG genes ranked by variance of raw counts."""
    n = max(1, int(counts.shape[0] * prob))
    row_var = np.var(counts, axis=1)
    return list(np.argsort(row_var)[::-1][:n])


# ---------------------------------------------------------------------------
# SVG index computation — called ONCE per dataset, result cached in core.py
# ---------------------------------------------------------------------------

def svg_indices_spatialde(counts_lognorm: np.ndarray, coords: np.ndarray,
                          prob: float = 0.2) -> List[int]:
    """Compute SVG gene indices using SpatialDE (run once on log-normalised counts).
    counts_lognorm: (n_genes, n_cells); coords: (n_cells, 2).
    Returns sorted list of gene row indices.
    """
    import pandas as pd
    import SpatialDE

    n_genes = counts_lognorm.shape[0]
    n = max(1, int(n_genes * prob))
    exp_tab = pd.DataFrame(counts_lognorm.T, columns=[f"g{i}" for i in range(n_genes)])
    X = pd.DataFrame(coords, columns=["x", "y"])
    try:
        results = SpatialDE.run(X, exp_tab)
        results = results.sort_values("qval", ascending=True)
        top_genes = results["g"].values[:n].tolist()
        return [int(g[1:]) for g in top_genes]
    except Exception:
        return list(np.argsort(np.var(counts_lognorm, axis=1))[::-1][:n])


def svg_indices_somde(counts_lognorm: np.ndarray, coords: np.ndarray,
                      prob: float = 0.2) -> List[int]:
    """Compute SVG gene indices using SOMDE (run once on log-normalised counts)."""
    import pandas as pd
    import somde

    n_genes = counts_lognorm.shape[0]
    n = max(1, int(n_genes * prob))
    try:
        k = max(4, int(np.sqrt(counts_lognorm.shape[1] / 4)))
        X = coords.astype(np.float32)
        exp_tab = pd.DataFrame(counts_lognorm.T, columns=[f"g{i}" for i in range(n_genes)])
        som = somde.SomNode(X, k)
        som.mtx(exp_tab)
        som.norm()
        result, _ = som.run()
        result = result.sort_values("qval", ascending=True)
        top_genes = result["g"].values[:n].tolist()
        return [int(g[1:]) for g in top_genes]
    except Exception:
        return list(np.argsort(np.var(counts_lognorm, axis=1))[::-1][:n])


def build_spatial_weights(coords: np.ndarray, k: int = 6):
    """Build a row-standardised KNN spatial weight matrix from coordinates.

    Returns (W_csr, S0) where W_csr is a float32 scipy CSR matrix and S0 is
    its element sum (= n_cells for row-standardised weights).
    Call once per dataset and pass the result to svg_indices_moran_W.
    """
    from scipy.spatial import KDTree
    from scipy.sparse import csr_matrix

    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    kk = min(k + 1, n)
    tree = KDTree(coords)
    _, idxs = tree.query(coords, k=kk)
    rows = np.repeat(np.arange(n), kk - 1)
    cols = idxs[:, 1:].ravel()
    weight = 1.0 / (kk - 1)
    data = np.full(len(rows), weight, dtype=np.float32)
    W = csr_matrix((data, (rows, cols)), shape=(n, n))
    return W, float(W.sum())


def svg_indices_moran(counts_lognorm: np.ndarray, coords: np.ndarray,
                      prob: float = 0.2) -> List[int]:
    """Vectorised Moran's I — builds W internally (use when coords change)."""
    try:
        W, S0 = build_spatial_weights(coords)
        return svg_indices_moran_W(counts_lognorm, W, S0, prob=prob)
    except Exception:
        return list(np.argsort(np.var(counts_lognorm, axis=1))[::-1][:
                    max(1, int(counts_lognorm.shape[0] * prob))])


def svg_indices_moran_W(counts_lognorm: np.ndarray, W, S0: float,
                        prob: float = 0.2) -> List[int]:
    """Vectorised Moran's I using a pre-built weight matrix W (CSR, float32).

    I_g = (n / S0) * (z_g @ W @ z_g) / (z_g @ z_g)
    All genes computed in one sparse matrix multiply — O(n_genes × n_cells × nnz).
    """
    n_genes, n_cells = counts_lognorm.shape
    n = max(1, int(n_genes * prob))
    try:
        X = counts_lognorm.astype(np.float32)
        X = X - X.mean(axis=1, keepdims=True)

        XW = X @ W                                    # (n_genes, n_cells)
        num   = np.einsum("ij,ij->i", XW, X)          # (n_genes,)
        denom = np.einsum("ij,ij->i", X, X)           # (n_genes,)
        denom[denom == 0] = 1.0

        morans = (n_cells / S0) * (num / denom)
        return list(np.argsort(morans)[::-1][:n])
    except Exception:
        return list(np.argsort(np.var(counts_lognorm, axis=1))[::-1][:n])


# ---------------------------------------------------------------------------
# Apply pre-computed indices to any base matrix
# ---------------------------------------------------------------------------

def apply_gene_indices(x: np.ndarray, indices: List[int]) -> np.ndarray:
    """Subset rows of x (n_genes, n_cells) by pre-computed gene indices."""
    return x[indices, :]
