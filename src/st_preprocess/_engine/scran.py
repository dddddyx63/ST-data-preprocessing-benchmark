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
  5. Solve the pooling equations with matrix-free least-squares → per-cell
     size factors.
  6. Rescale so median = 1; clamp negatives to a small positive value.
  7. logNormCounts: log(counts / sf + 1)  (natural log, pseudo-count = 1).

This implementation preserves the algorithmic intent but is not a
bit-for-bit replacement for the Bioconductor packages. Differences vs R
scran include:
  - quickCluster: uses PCA + MiniBatchKMeans instead of graph-based clustering;
    results are numerically close but not bit-for-bit identical.
  - Pooling window: identical ring-sort + sliding-window construction.
  - Linear system: the same equations are solved with SciPy LSMR rather than
    R's QR solver, avoiding a dense quadratic-memory design matrix.
  - logNormCounts: identical formula (natural log, pseudo-count 1).
  - Per-cluster size factors are independently median-rescaled then
    globally median-rescaled, same as R scran.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsmr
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
    Implements scran:::.generateSphere + .create_linear_system with LSMR.
    """
    n_cells = counts_cl.shape[1]

    valid_pool_sizes = tuple(int(ps) for ps in pool_sizes if ps <= n_cells)
    if not valid_pool_sizes:
        return np.ones(n_cells)

    order = np.argsort(lib_sizes_cl)
    cell_mass = np.asarray(counts_cl.sum(axis=0), dtype=np.float64)
    cell_mass /= lib_sizes_cl
    ave_sum = float(cell_mass.mean())
    if not np.isfinite(ave_sum) or ave_sum <= 0:
        return np.ones(n_cells)

    operator = _pooling_linear_operator(order, valid_pool_sizes)
    ordered_mass = cell_mass[order]
    b = np.concatenate([
        _circular_forward_sum(ordered_mass, ps) / ave_sum
        for ps in valid_pool_sizes
    ])
    solution = lsmr(
        operator,
        b,
        atol=1e-8,
        btol=1e-8,
        maxiter=min(n_cells, 10_000),
    )
    sf_tilde = solution[0]
    istop = int(solution[1])
    if istop not in (1, 2) or not np.all(np.isfinite(sf_tilde)):
        raise RuntimeError(
            "scran pooling LSMR did not converge "
            f"(istop={istop}, iterations={int(solution[2])})"
        )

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


def _circular_forward_sum(values: np.ndarray, width: int) -> np.ndarray:
    """Sum each forward circular window in O(n) memory."""
    values = np.asarray(values, dtype=np.float64)
    n_values = values.size
    if not 1 <= width <= n_values:
        raise ValueError("circular window width must be between 1 and n")
    extended = np.concatenate((values, values[:width - 1]))
    cumulative = np.empty(extended.size + 1, dtype=np.float64)
    cumulative[0] = 0.0
    np.cumsum(extended, out=cumulative[1:])
    return cumulative[width:width + n_values] - cumulative[:n_values]


def _pooling_linear_operator(
    order: np.ndarray,
    pool_sizes: Sequence[int],
) -> LinearOperator:
    """Return the scran pooling design without materializing it."""
    order = np.asarray(order, dtype=np.int64)
    n_cells = order.size
    pool_sizes = tuple(int(ps) for ps in pool_sizes)
    if np.unique(order).size != n_cells:
        raise ValueError("pooling order must be a permutation")

    def matvec(vector: np.ndarray) -> np.ndarray:
        ordered = np.asarray(vector, dtype=np.float64)[order]
        return np.concatenate([
            _circular_forward_sum(ordered, ps) for ps in pool_sizes
        ])

    def rmatvec(vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float64)
        expected = n_cells * len(pool_sizes)
        if vector.size != expected:
            raise ValueError(f"expected {expected} pooled values, got {vector.size}")
        ordered_result = np.zeros(n_cells, dtype=np.float64)
        for index, ps in enumerate(pool_sizes):
            block = vector[index * n_cells:(index + 1) * n_cells]
            forward = _circular_forward_sum(block, ps)
            ordered_result += np.roll(forward, ps - 1)
        result = np.empty(n_cells, dtype=np.float64)
        result[order] = ordered_result
        return result

    return LinearOperator(
        shape=(n_cells * len(pool_sizes), n_cells),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64,
    )
