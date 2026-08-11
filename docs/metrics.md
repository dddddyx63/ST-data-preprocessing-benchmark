# NC, SF, and GSR benchmark metrics

This document describes the metric implementations derived from the original
benchmark tasks and the accompanying SC-to-ST expression simulation.

Install the optional benchmark dependencies before calculating GSR or running
SC-to-ST marker selection:

```bash
python -m pip install ".[benchmark]"
```

NC and SF use the base NumPy, SciPy, and scikit-learn dependencies. GSR uses
Scanpy, igraph, and leidenalg.

## Neighborhood consistency (NC)

NC measures whether two random halves of the gene panel recover similar
cell-neighborhood graphs after the same preprocessing workflow.

For each repeat:

1. randomly permute the genes;
2. split them into two halves;
3. calculate a randomized-SVD PCA embedding for each half;
4. construct a K-nearest-neighbor graph for each embedding;
5. count the shared neighbors for each cell;
6. average the intersection count across cells.

For cell `i`, the score is based on:

```text
|N1(i) ∩ N2(i)|
```

and the dataset score is:

```text
NC = sum_i |N1(i) ∩ N2(i)| / n_cells
```

The benchmark-compatible score ranges from zero to `K`, not zero to one.
Higher values indicate more stable neighborhoods. The default calculation uses
five repeats, 20 principal components, and 50 neighbors.

Calculate NC on one already processed matrix:

```python
from st_preprocess import neighborhood_consistency

score = neighborhood_consistency(
    processed.X,
    n_neighbors=50,
    n_components=20,
    n_repeats=5,
    random_state=42,
)
```

Evaluate selected preprocessing workflows directly from raw counts:

```python
from st_preprocess import Preprocessor, evaluate_nc

preprocessor = Preprocessor.canonical_371()
result = evaluate_nc(
    preprocessor,
    adata.layers["counts"],
    methods=["log(y/s + 1)_mean", "scran"],
)
```

## Simulated fidelity (SF)

SF evaluates whether preprocessing recovers neighborhoods defined by a known
simulated expression trajectory.

The implementation provides two simulations:

- `random_walk`: branching Gaussian random-walk expression offsets;
- `linear_walk`: piecewise linear trajectories with small Gaussian noise.

The observed reference data determine gene-wise expression variance, library
sizes, and negative-binomial dispersion. The simulator returns:

- negative-binomial sampled UMI counts;
- the ground-truth log-expression offset for every cell and gene.

PCA and KNN graphs are calculated separately for the ground truth and the
preprocessed simulated counts. SF is their mean per-cell neighbor
intersection:

```text
SF = sum_i |N_truth(i) ∩ N_processed(i)| / n_cells
```

Like NC, SF ranges from zero to `K`. Higher values indicate better recovery of
the simulated biological trajectory.

```python
from st_preprocess import Preprocessor, evaluate_sf

result = evaluate_sf(
    Preprocessor.canonical_371(),
    adata.layers["counts"],
    methods=["log(y/s + 1)_mean", "Deseq2"],
    trajectories=("random_walk", "linear_walk"),
    random_state=42,
)
```

The returned DataFrame contains one row per workflow and one column per
trajectory.

## Gene structure recovery (GSR)

GSR evaluates recovery of known cell-type structure in an ST-like dataset
constructed from annotated single-cell data.

For each processed matrix:

1. calculate PCA;
2. build a Scanpy neighbor graph;
3. run Leiden clustering;
4. adjust the Leiden resolution toward the known number of cell types;
5. compare Leiden clusters with the true cell-type labels using adjusted Rand
   index (ARI).

```text
GSR = ARI(true cell types, Leiden clusters)
```

ARI is usually between zero and one, with one indicating perfect agreement.
Negative values are possible when agreement is worse than random expectation.

```python
from st_preprocess import Preprocessor, evaluate_gsr

result = evaluate_gsr(
    Preprocessor.canonical_371(),
    simulated_adata.X,
    labels=simulated_adata.obs["cell_type"],
    methods=["log(y/s + 1)_mean", "Deseq2"],
)
```

## SC-to-ST expression transformation

`transform_sc_to_st` follows the benchmark's SC-to-ST construction workflow:

1. optionally select the donor with the most cells;
2. remove cell types with too few source cells;
3. rank marker genes after temporary total-count normalization and log1p;
4. create a balanced panel matching the ST reference gene-panel size;
5. simulate mis-segmentation by adding fractions of source cells to targets;
6. simulate random `+1/-1` count events;
7. stratified-subsample cells to the ST reference cell count;
8. binomially thin reads toward the ST median reads per cell.

The output retains the true source cell-type labels for GSR. It does not copy
or invent spatial coordinates.

```python
import anndata as ad
from st_preprocess import SCToSTConfig, transform_sc_to_st

single_cell = ad.read_h5ad("single_cell_counts.h5ad")
st_reference = ad.read_h5ad("spatial_reference.h5ad")

simulated = transform_sc_to_st(
    single_cell,
    st_reference,
    SCToSTConfig(
        cell_type_key="cell_type",
        donor_key="donor_id",
        random_state=42,
    ),
)
simulated.write_h5ad("sc_to_st.h5ad")
```

The percentages in `SCToSTConfig` are literal percentages. For example,
`noise_percentage=0.05` means `0.05%`, matching the reference script.

## Command-line scripts

Create an ST-like dataset:

```bash
python scripts/sc_to_st_transformation.py \
  --sc single_cell_counts.h5ad \
  --st spatial_reference.h5ad \
  --output sc_to_st.h5ad \
  --cell-type-key cell_type
```

Calculate NC:

```bash
python scripts/evaluate_metrics.py nc input.h5ad nc.csv \
  --counts-layer counts \
  --method 'log(y/s + 1)_mean' \
  --method Deseq2
```

Calculate SF:

```bash
python scripts/evaluate_metrics.py sf input.h5ad sf.csv \
  --counts-layer counts \
  --method 'log(y/s + 1)_mean'
```

Calculate GSR on the SC-to-ST dataset:

```bash
python scripts/evaluate_metrics.py gsr sc_to_st.h5ad gsr.csv \
  --cell-type-key cell_type \
  --method 'log(y/s + 1)_mean'
```

## Reproducibility notes

The original benchmark used FAISS for KNN searches. This standalone package
uses scikit-learn exact Euclidean neighbors to avoid a mandatory GPU/FAISS
dependency. Scores should follow the same definition, but neighbor ties can
produce small differences.

The trajectory simulators are ports of the benchmark NumPy implementations.
GSR retains the Scanpy/Leiden dependency and resolution-adjustment procedure.
Exact reconstruction of published score files also requires the original
software versions, input filtering, random state, and dataset-specific task
configuration.

