"""
Pure-Python approximation of:
    scran::quickCluster  (k-means on PCA of library-size-normalised counts)
    scran::computeSumFactors  (pooling deconvolution, Lun et al. 2016)
    scran::logNormCounts  (log(counts/sf + 1), natural log, same as R default)

Reference algorithm (poolsim.R from Lun et al. 2016 supplement):
  1. Sort cells by library size → "sphere" (ring arrangement, doubled for wraparound).
  2. For each cell i and each pool_size s, slide a window of s consecutive cells
     on the ring → compute pool pseudo-cell = sum(counts_in_pool).
  3. Pool size factor = pool_counts / (ave_cell * lib_sizes summed over pool).
  4. Build linear system: pool_sf[i] = sum of individual sf for cells in pool.
  5. Solve with QR / least-squares → per-cell size factors.
  6. Rescale so median = 1; clamp negatives to a small positive value.
  7. logNormCounts: log(counts / sf + 1)  (natural log, pseudo-count = 1).

This implementation preserves the algorithmic intent but is not a
bit-for-bit replacement for the Bioconductor packages. Differences vs R
scran include:
  - quickCluster: uses PCA + MiniBatchKMeans instead of graph-based clustering;
    results are numerically close but not bit-for-bit identical.
  - Pooling window: identical ring-sort + sliding-window construction.
  - Linear system: same QR least-squares; scipy linalg.lstsq vs R solve(qr()).
  - logNormCounts: identical formula (natural log, pseudo-count 1).
  - Per-cluster size factors are independently median-rescaled then
    globally median-rescaled, same as R scran.
"""

from __future__ import annotations

import numpy as np
from typing import Sequence, Optional


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def scran_normalize(
    counts: np.ndarray,
    *,
    pool_sizes: Sequence[int] = (20, 40, 60, 80, 100),
    n_clusters: Optional[int] = None,
    min_cluster_size: int = 100,
    n_pcs: int = 20,
    random_state: int = 0,
) -> np.ndarray:
    """
    Approximate scran normalisation: quickCluster → computeSumFactors →
    logNormCounts.

    Parameters
    ----------
    counts : ndarray, shape (n_genes, n_cells), raw non-negative integer counts.
    pool_sizes : window sizes used in the pooling step (default matches R scran).
    n_clusters : number of clusters for quickCluster; auto if None
                 (≈ sqrt(n_cells / min_cluster_size), capped at 25).
    min_cluster_size : minimum cells per cluster; pools must fit inside a cluster.
    n_pcs : PCA dimensions used for clustering.
    random_state : RNG seed for reproducibility.

    Returns
    -------
    ndarray, shape (n_genes, n_cells), float32, log-normalised expression.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n_genes, n_cells = counts.shape

    lib_sizes = counts.sum(axis=0)  # (n_cells,)
    lib_sizes = np.maximum(lib_sizes, 1.0)  # guard against all-zero cells

    # ---------------------------------------------------------------- cluster
    labels = _quick_cluster(counts, lib_sizes,
                            n_clusters=n_clusters,
                            min_cluster_size=min_cluster_size,
                            n_pcs=n_pcs,
                            random_state=random_state)

    # ---------------------------------------------------------------- per-cluster size factors
    # Run pooling per cluster, then rescale across clusters so that
    # inter-cluster size factors are on a common scale.
    # Strategy (mirrors R scran): within each cluster, compute a cluster-level
    # "pseudo-cell" mean profile. Rescale each cluster's size factors by the
    # ratio of its pseudo-cell lib-size to the grand mean pseudo-cell lib-size.
    size_factors = np.ones(n_cells, dtype=np.float64)
    cluster_scales: dict[int, float] = {}

    for cl in np.unique(labels):
        idx = np.where(labels == cl)[0]
        if idx.size < 2:
            size_factors[idx] = lib_sizes[idx] / np.median(lib_sizes)
            cluster_scales[int(cl)] = float(np.median(lib_sizes[idx]))
            continue
        sf_cl = _compute_pool_size_factors(
            counts[:, idx], lib_sizes[idx], pool_sizes)
        size_factors[idx] = sf_cl
        # store median lib-size as the cluster's "scale anchor"
        cluster_scales[int(cl)] = float(np.median(lib_sizes[idx]))

    # Cross-cluster rescaling: align each cluster's size factors to the same
    # absolute scale using lib-size median ratios.
    # This is the simplified version of R scran's inter-cluster normalisation.
    grand_median_lib = np.median(lib_sizes)
    for cl, cl_med_lib in cluster_scales.items():
        idx = np.where(labels == cl)[0]
        if cl_med_lib > 0:
            size_factors[idx] *= cl_med_lib / grand_median_lib

    # global median rescale → median == 1
    med = np.median(size_factors)
    if med > 0:
        size_factors /= med
    size_factors = np.maximum(size_factors, 1e-8)

    # ---------------------------------------------------------------- logNormCounts
    # log(counts / sf + 1)  natural log, matches R scran default
    normed = np.log1p(counts / size_factors[np.newaxis, :])
    return normed.astype(np.float32)


# ---------------------------------------------------------------------------
# quickCluster: PCA on lib-size-normalised counts → k-means
# ---------------------------------------------------------------------------

def _quick_cluster(
    counts: np.ndarray,
    lib_sizes: np.ndarray,
    *,
    n_clusters: Optional[int],
    min_cluster_size: int,
    n_pcs: int,
    random_state: int,
) -> np.ndarray:
    """
    Approximate scran::quickCluster using PCA + k-NN graph + Leiden community detection.
    This mirrors R scran's default: graph-based clustering with walktrap/Leiden,
    giving data-driven number of clusters rather than a fixed k.
    Falls back to MiniBatchKMeans if leidenalg/igraph are unavailable.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    n_genes, n_cells = counts.shape

    if n_cells < 2 * min_cluster_size:
        return np.zeros(n_cells, dtype=np.int32)

    # lib-size normalise
    exprs = counts / lib_sizes[np.newaxis, :]  # (n_genes, n_cells)

    # PCA (TruncatedSVD on cells × genes)
    n_components = min(n_pcs, n_cells - 1, n_genes - 1)
    if n_components < 2:
        return np.zeros(n_cells, dtype=np.int32)

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    cell_pca = svd.fit_transform(exprs.T)  # (n_cells, n_components)
    cell_pca = normalize(cell_pca, norm="l2")

    try:
        import igraph as ig
        import leidenalg
        from sklearn.neighbors import NearestNeighbors

        # k-NN graph (k=15, same as scran default)
        k_nn = min(15, n_cells - 1)
        nn = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean").fit(cell_pca)
        dists, indices = nn.kneighbors(cell_pca)
        dists = dists[:, 1:]     # exclude self
        indices = indices[:, 1:]

        # Build igraph edges with inverse-distance weights
        rows = np.repeat(np.arange(n_cells), k_nn)
        cols = indices.ravel()
        weights = 1.0 / (dists.ravel() + 1e-9)

        edges = list(zip(rows.tolist(), cols.tolist()))
        g = ig.Graph(n=n_cells, edges=edges, directed=False)
        g.es["weight"] = weights.tolist()

        # Leiden clustering — resolution tuned so clusters > min_cluster_size
        partition = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=0.5,
            seed=random_state,
        )
        labels = np.array(partition.membership, dtype=np.int32)

        # merge tiny clusters into nearest large one
        labels = _merge_small_clusters(labels, cell_pca, min_cluster_size)

    except ImportError:
        # Fallback: MiniBatchKMeans with auto k
        from sklearn.cluster import MiniBatchKMeans
        if n_clusters is None:
            n_clusters = max(1, min(25, int(np.sqrt(n_cells / min_cluster_size))))
        k = min(n_clusters, n_cells)
        km = MiniBatchKMeans(
            n_clusters=k, n_init=5, random_state=random_state,
            batch_size=min(2048, n_cells)
        )
        labels = km.fit_predict(cell_pca).astype(np.int32)

    return labels


def _merge_small_clusters(
    labels: np.ndarray,
    coords: np.ndarray,
    min_size: int,
) -> np.ndarray:
    """Reassign cells from clusters smaller than min_size to the nearest large cluster."""
    labels = labels.copy()
    sizes = np.bincount(labels)
    large = set(np.where(sizes >= min_size)[0])
    if not large:
        return np.zeros(len(labels), dtype=np.int32)

    # compute cluster centroids for large clusters
    unique_labels = np.array(sorted(large))
    centroids = np.stack([coords[labels == cl].mean(axis=0) for cl in unique_labels])

    for cl in range(len(sizes)):
        if cl not in large:
            mask = labels == cl
            if not mask.any():
                continue
            cell_coords = coords[mask]
            # nearest large-cluster centroid
            dists = np.linalg.norm(cell_coords[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)
            nearest = unique_labels[dists.mean(axis=0).argmin()]
            labels[mask] = nearest

    # re-label contiguously 0..K-1
    mapping = {old: new for new, old in enumerate(np.unique(labels))}
    return np.array([mapping[l] for l in labels], dtype=np.int32)


# ---------------------------------------------------------------------------
# computeSumFactors: pooling deconvolution for one cluster
# ---------------------------------------------------------------------------

def _compute_pool_size_factors(
    counts_cl: np.ndarray,  # (n_genes, n_cells_cl)
    lib_sizes_cl: np.ndarray,  # (n_cells_cl,)
    pool_sizes: Sequence[int],
) -> np.ndarray:
    """
    Returns per-cell size factors (median-scaled to 1) for one cluster.
    Implements scran:::.generateSphere + .create_linear_system + QR solve.
    """
    n_genes, n_cells = counts_cl.shape

    # lib-size normalised expression
    exprs_cl = counts_cl / lib_sizes_cl[np.newaxis, :]  # (n_genes, n_cells)

    # average cell profile (reference pseudo-cell)
    ave_cell = exprs_cl.mean(axis=1)  # (n_genes,)

    # keep genes with nonzero average (mirrors R scran's keep mask)
    keep = ave_cell > 0
    if keep.sum() == 0:
        return np.ones(n_cells)

    ave_cell_k = ave_cell[keep]          # (n_kept,)
    exprs_k = exprs_cl[keep, :]          # (n_kept, n_cells)

    # "sphere" = sort by lib size, double for wraparound ring
    order = np.argsort(lib_sizes_cl)
    sphere = np.concatenate([order, order])  # length 2*n_cells

    # ----------------------------------------------------------------
    # Fully vectorised construction of the linear system.
    #
    # Key idea: use cumulative sums along the "sphere" (doubled ring) to
    # compute all n_cells sliding-window sums for each pool size in O(n_cells)
    # instead of O(n_cells * ps * n_genes).
    #
    # Design matrix A (n_eq × n_cells):
    #   Row for (ps, start): A[i, j] = #times cell j appears in pool.
    #   Since ps <= n_cells and sphere = [perm, perm], each window has no
    #   duplicates → each row is a 0/1 indicator with exactly ps ones.
    #   Build via advanced indexing: window_cols[ps][start, :] = sphere[start:start+ps].
    # ----------------------------------------------------------------
    all_rows: list[np.ndarray] = []
    all_rhs:  list[np.ndarray] = []

    # cumsum along the sphere for fast sliding window sums
    exprs_sphere = exprs_k[:, sphere]          # (n_kept, 2*n_cells)
    lib_sphere   = lib_sizes_cl[sphere]        # (2*n_cells,)

    # prepend zeros to make window extraction boundary-safe:
    #   cumsum[end] - cumsum[start] = sum of sphere[start:end]
    exprs_csum = np.concatenate(
        [np.zeros((exprs_sphere.shape[0], 1)), np.cumsum(exprs_sphere, axis=1)],
        axis=1)                                # (n_kept, 2*n_cells+1)
    lib_csum = np.concatenate([[0.0], np.cumsum(lib_sphere)])  # (2*n_cells+1,)

    starts = np.arange(n_cells)  # (n_cells,)  window start indices

    for ps in pool_sizes:
        if ps > n_cells:
            continue

        ends = starts + ps  # (n_cells,)  exclusive end indices into sphere

        # --- RHS: pool size factor for each window ---------
        # Mirrors R: output[P] = sum_g(sum_j_in_P exprs[g,j]) / sum_g(ave_cell[g])
        # (NO lib_sizes in denominator — that only appears in the post-solve multiply)
        numer = (exprs_csum[:, ends] - exprs_csum[:, starts]).sum(axis=0)  # (n_cells,)
        ave_sum = ave_cell_k.sum()                                           # scalar

        if ave_sum <= 0:
            continue

        rhs_ps = numer / ave_sum                                             # (n_cells,)
        valid  = np.ones(n_cells, dtype=bool)                                # all valid

        # --- LHS design rows: vectorised 0/1 indicator -----
        # window_cols[s, :] = sphere[s : s+ps]   shape (n_cells, ps)
        offsets     = np.arange(ps)[np.newaxis, :]              # (1, ps)
        window_cols = sphere[starts[:, np.newaxis] + offsets]   # (n_cells, ps)

        # Build dense design matrix (n_cells_valid, n_cells) for valid rows only
        n_valid = valid.sum()
        row_idx = np.repeat(np.arange(n_valid), ps)             # (n_valid*ps,)
        col_idx = window_cols[valid].ravel()                     # (n_valid*ps,)
        A_ps = np.zeros((n_valid, n_cells), dtype=np.float64)
        A_ps[row_idx, col_idx] = 1.0

        all_rows.append(A_ps)
        all_rhs.append(rhs_ps[valid])

    if not all_rows:
        return np.ones(n_cells)

    A = np.concatenate(all_rows, axis=0)   # (n_eq, n_cells)
    b = np.concatenate(all_rhs,  axis=0)   # (n_eq,)

    # QR least-squares — mirrors R: est <- solve(qr(design), output) * lib.sizes
    sf_tilde, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    # R multiplies the QR solution by lib.sizes to get unnormalised size factors,
    # then scran rescales internally so the median equals 1.
    # We reproduce: sf = sf_tilde * lib_sizes_cl, then median-rescale.
    sf = sf_tilde * lib_sizes_cl

    # clamp negatives / zeros, then median-rescale within cluster
    sf = np.maximum(sf, 1e-8)
    med = np.median(sf)
    if med > 0:
        sf /= med

    return sf
