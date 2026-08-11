"""Create an ST-like expression dataset from annotated scRNA-seq counts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SCToSTConfig:
    """Parameters for the SC-to-ST expression simulation."""

    cell_type_key: str = "cell_type"
    donor_key: str | None = "donor_id"
    select_largest_donor: bool = True
    use_raw: bool = True
    min_cells_per_type: int = 11
    marker_rank_genes: int = 50
    random_marker_percentage: float = 0.0
    noise_percentage: float = 0.05
    missegmentation_percentage: float = 0.05
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.min_cells_per_type < 1 or self.marker_rank_genes < 1:
            raise ValueError("cell and marker thresholds must be positive")
        for name in (
            "random_marker_percentage", "noise_percentage",
            "missegmentation_percentage",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 100:
                raise ValueError(f"{name} must be between zero and 100")


def _dense_integer(matrix: Any) -> np.ndarray:
    try:
        from scipy import sparse
        if sparse.issparse(matrix):
            matrix = matrix.toarray()
    except ImportError:
        pass
    counts = np.asarray(matrix)
    if counts.ndim != 2 or not np.isfinite(counts).all():
        raise ValueError("SC counts must be a finite two-dimensional matrix")
    if np.any(counts < 0):
        raise ValueError("SC counts must be non-negative")
    return np.rint(counts).astype(np.int64, copy=False)


def _markers(adata: Any, key: str, n_genes: int) -> pd.DataFrame:
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError(
            "SC-to-ST simulation requires `pip install st-preprocess[benchmark]`"
        ) from exc
    work = adata.copy()
    work.obs[key] = pd.Categorical(work.obs[key].astype(str))
    sc.pp.normalize_total(work, target_sum=1000)
    sc.pp.log1p(work)
    groups = work.obs[key].astype(str).unique()
    n_genes = min(n_genes, work.n_vars)
    if len(groups) == 1:
        means = np.asarray(work.X.mean(axis=0)).ravel()
        genes = work.var_names[np.argsort(means)[::-1][:n_genes]].to_numpy()
        return pd.DataFrame({str(groups[0]): genes})
    sc.tl.rank_genes_groups(
        work, groupby=key, method="t-test", n_genes=n_genes, use_raw=False)
    return pd.DataFrame(work.uns["rank_genes_groups"]["names"])


def _gene_panel(
    var_names: pd.Index,
    markers: pd.DataFrame,
    target: int,
    random_percentage: float,
    rng: np.random.Generator,
) -> list[str]:
    target = min(target, len(var_names))
    available = set(map(str, var_names))
    selected: list[str] = []
    seen: set[str] = set()
    for rank in range(markers.shape[0]):
        for group in markers.columns:
            gene = str(markers.at[rank, group])
            if gene in available and gene not in seen:
                selected.append(gene)
                seen.add(gene)
                if len(selected) == target:
                    break
        if len(selected) == target:
            break
    if len(selected) < target:
        remaining = np.array([str(g) for g in var_names if str(g) not in seen])
        selected.extend(rng.choice(
            remaining, size=target - len(selected), replace=False).tolist())

    replace = int(target * random_percentage / 100.0)
    alternatives = np.array(
        [str(g) for g in var_names if str(g) not in set(selected)])
    replace = min(replace, len(alternatives), len(selected))
    if replace:
        positions = rng.choice(len(selected), size=replace, replace=False)
        replacements = rng.choice(alternatives, size=replace, replace=False)
        for position, gene in zip(positions, replacements):
            selected[int(position)] = str(gene)
    return selected


def _missegment(
    counts: np.ndarray, percentage: float, rng: np.random.Generator
) -> int:
    events = int(counts.shape[0] * percentage / 100.0)
    for _ in range(events):
        source = int(rng.integers(counts.shape[0]))
        target = int(rng.integers(counts.shape[0]))
        weight = int(rng.integers(10)) / 10.0
        counts[target] += np.floor(counts[source] * weight).astype(np.int64)
    return events


def _add_noise(
    counts: np.ndarray,
    percentage: float,
    rng: np.random.Generator,
    chunk_size: int = 1_000_000,
) -> int:
    events = int(float(counts.sum(dtype=np.float64)) * percentage / 100.0)
    remaining = events
    while remaining:
        amount = min(remaining, chunk_size)
        rows = rng.integers(counts.shape[0], size=amount)
        columns = rng.integers(counts.shape[1], size=amount)
        changes = rng.choice(np.array([-1, 1], dtype=np.int8), size=amount)
        np.add.at(counts, (rows, columns), changes)
        remaining -= amount
    np.maximum(counts, 0, out=counts)
    return events


def _stratified_indices(
    labels: pd.Series,
    target: int,
    rng: np.random.Generator,
) -> np.ndarray:
    labels = labels.astype(str)
    counts = labels.value_counts(sort=False)
    target = min(target, int(counts.sum()))
    exact = counts / counts.sum() * target
    allocation = np.minimum(np.floor(exact).astype(int), counts)
    missing = target - int(allocation.sum())
    order = (exact - allocation).sort_values(ascending=False).index
    while missing:
        progressed = False
        for label in order:
            if allocation[label] < counts[label]:
                allocation[label] += 1
                missing -= 1
                progressed = True
                if not missing:
                    break
        if not progressed:
            break
    selected: list[int] = []
    values = labels.to_numpy()
    for label, amount in allocation.items():
        positions = np.flatnonzero(values == label)
        selected.extend(rng.choice(
            positions, size=int(amount), replace=False).tolist())
    return np.sort(np.asarray(selected, dtype=int))


def transform_sc_to_st(
    sc_adata: Any,
    st_reference: Any,
    config: SCToSTConfig | None = None,
) -> Any:
    """Create ST-like expression counts using an ST dataset as the target.

    The output matches the target gene-panel size, number of cells, and median
    reads per cell when the source data have sufficient genes, cells, and
    sequencing depth. Spatial coordinates are deliberately not fabricated.
    """
    try:
        import anndata as ad
        from scipy import sparse
    except ImportError as exc:
        raise ImportError(
            "SC-to-ST simulation requires `pip install st-preprocess[benchmark]`"
        ) from exc
    if not isinstance(sc_adata, ad.AnnData) or not isinstance(st_reference, ad.AnnData):
        raise TypeError("sc_adata and st_reference must be AnnData objects")
    cfg = config or SCToSTConfig()
    rng = np.random.default_rng(cfg.random_state)

    source = (
        sc_adata.raw.to_adata()
        if cfg.use_raw and sc_adata.raw is not None else sc_adata.copy())
    source.var_names_make_unique()
    if cfg.cell_type_key not in source.obs:
        raise KeyError(f"missing cell-type column {cfg.cell_type_key!r}")

    selected_donor = ""
    if (cfg.select_largest_donor and cfg.donor_key
            and cfg.donor_key in source.obs):
        selected_donor = str(source.obs[cfg.donor_key].value_counts().index[0])
        source = source[
            source.obs[cfg.donor_key].astype(str) == selected_donor].copy()
    labels = source.obs[cfg.cell_type_key].astype(str)
    retained = labels.value_counts()
    retained = retained[retained >= cfg.min_cells_per_type].index
    source = source[labels.isin(retained)].copy()
    if source.n_obs == 0:
        raise ValueError("no cells remain after cell-type filtering")

    target_totals = np.asarray(st_reference.X.sum(axis=1)).ravel()
    if target_totals.size == 0:
        raise ValueError("ST reference contains no cells")
    target_cells = int(st_reference.n_obs)
    target_genes = int(st_reference.n_vars)
    target_median = float(np.median(target_totals))

    markers = _markers(source, cfg.cell_type_key, cfg.marker_rank_genes)
    panel = _gene_panel(
        source.var_names, markers, target_genes,
        cfg.random_marker_percentage, rng)
    source = source[:, panel].copy()
    counts = _dense_integer(source.X)
    missegmentation_events = _missegment(
        counts, cfg.missegmentation_percentage, rng)
    noise_events = _add_noise(counts, cfg.noise_percentage, rng)

    if source.n_obs > target_cells:
        keep = _stratified_indices(
            source.obs[cfg.cell_type_key], target_cells, rng)
        source = source[keep].copy()
        counts = counts[keep]

    current_median = float(np.median(counts.sum(axis=1)))
    if current_median <= 0:
        raise ValueError("median SC reads per cell is zero")
    thinning_probability = min(target_median / current_median, 1.0)
    if thinning_probability < 1:
        counts = rng.binomial(counts, thinning_probability)

    output = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=source.obs.copy(),
        var=source.var.copy(),
    )
    metadata = asdict(cfg)
    metadata.update({
        "selected_donor": selected_donor,
        "missegmentation_events": missegmentation_events,
        "noise_events": noise_events,
        "target_n_cells": target_cells,
        "target_n_genes": target_genes,
        "target_median_reads_per_cell": target_median,
        "source_median_before_thinning": current_median,
        "read_thinning_probability": thinning_probability,
        "result_n_cells": int(output.n_obs),
        "result_n_genes": int(output.n_vars),
        "result_median_reads_per_cell": float(
            np.median(np.asarray(output.X.sum(axis=1)).ravel())),
        "note": "ST-like expression only; no spatial coordinates were assigned.",
    })
    output.uns["sc_to_st_transformation"] = metadata
    return output

