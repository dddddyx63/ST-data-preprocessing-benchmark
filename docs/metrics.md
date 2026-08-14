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

`evaluate_nc` first retains cells whose total count is strictly greater than
`min_counts` (default: 40), then removes genes that are zero across the
retained cells. This matches the benchmark task runner; metric functions called
directly on an already processed matrix do not apply count filtering.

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
simulated expression trajectory. The public matrix orientation is always
cells × genes.

### 1. Input filtering

`evaluate_sf` first retains cells whose total count is strictly greater than
`min_counts` (default: 40), then removes genes that are zero in every retained
cell. The simulator also defensively removes any remaining zero-count cells or
genes. At least two cells and two genes must remain.

After count simulation, a second filter retains simulated cells with more than
20 total counts and genes observed in at least one simulated cell. Exactly the
same cell and gene masks are applied to the ground-truth expression offsets.

### 2. Estimate simulation parameters from observed counts

Let `Y_gc` be the reference UMI count for gene `g` in cell `c`. Library-size
factors are:

```text
s_c = sum_g Y_gc / mean_c(sum_g Y_gc)
```

The reference matrix is log-normalized as:

```text
L_gc = log(1 + Y_gc / s_c)
```

For every gene, the simulator estimates the observed log-expression variance:

```text
sigma_g^2 = max(Var_c(L_gc), 0.01)
```

Negative-binomial overdispersion is estimated by moments from the raw counts:

```text
alpha_g = max((Var_c(Y_gc) - Mean_c(Y_gc)) / Mean_c(Y_gc)^2, 0)
```

The negative-binomial size parameter is `1 / alpha_g`. Genes with essentially
zero estimated overdispersion use a large size value (`1e6`), which
approximates the Poisson limit.

### 3. Generate the random-walk ground truth

The implementation provides two simulations:

- `random_walk`: branching Gaussian random-walk expression offsets;
- `linear_walk`: piecewise linear trajectories with small Gaussian noise.

For the random walk, the first cell receives an independent standard-normal
offset vector. Normally, cell `c` uses cell `c-1` as its parent:

```text
delta_c = delta_(c-1) + Normal(0, I)
```

At every `random_walk_branch_length` cells (default: 13), a uniformly sampled
earlier cell becomes the parent, creating a new branch:

```text
parent_c ~ Uniform({0, ..., c-1})
delta_c = delta_parent_c + Normal(0, I)
```

### 4. Generate the linear-walk ground truth

The linear walk uses piecewise linear paths. Each branch has a start vector
and an end vector. For position `t` in a branch of length `B`:

```text
mean_delta_t = start + (end - start) * (t / B)
delta_t = mean_delta_t + Normal(0, 0.1^2 I)
```

At a new branch, an earlier simulated cell is sampled. Its offset plus small
Gaussian noise defines the new start, while a broader Gaussian vector defines
the new endpoint. The default linear branch length is 1200.

### 5. Match observed gene-wise variation

Raw simulated offsets are centered per gene and rescaled so their variance
matches `sigma_g^2` estimated from the reference data:

```text
delta_gc <- (delta_gc - mean_c(delta_gc))
            * sqrt(sigma_g^2 / Var_c(delta_gc))
```

These rescaled offsets are the ground truth used by SF; they are not the
sampled UMI counts.

### 6. Sample negative-binomial UMI counts

The baseline log-expression fraction is:

```text
mu_g = log(sum_c Y_gc / sum_gc Y_gc) - sigma_g^2 / 2
```

Using the original library size `N_c = sum_g Y_gc`, the simulated mean is:

```text
M_gc = N_c * exp(mu_g + delta_gc)
```

The observed matrix passed to preprocessing is then sampled as:

```text
Y_sim_gc ~ NegativeBinomial(mean=M_gc, size=1/alpha_g)
```

Consequently, SF compares a known latent trajectory with a noisy UMI matrix
generated from that trajectory.

### 7. Preprocess and calculate the SF score

Before simulation, `evaluate_sf` retains cells whose total count is strictly
greater than `min_counts` (default: 40), then removes genes that are zero after
that cell filter. After simulation, it retains simulated cells with totals
strictly greater than 20 and recomputes the nonzero-gene mask on those retained
cells. The same cell and gene masks are applied to the ground truth.

Each selected workflow is applied independently to the same simulated counts.
The ground truth and processed matrices may have different feature counts—for
example, an HVG workflow keeps fewer genes—because PCA is computed separately.

Before PCA, every feature is centered. Randomized SVD uses a fixed internal
seed of zero and four power iterations. The actual component count is:

```text
min(n_components, n_cells - 1, n_features)
```

Exact Euclidean KNN graphs are built separately from the ground-truth and
processed embeddings. Self-neighbors are removed and `K` is capped at
`n_cells - 1`. For cell `i`, let `N_truth(i)` and `N_processed(i)` be its two
neighbor sets. The score is:

```text
SF = sum_i |N_truth(i) ∩ N_processed(i)| / n_cells
```

Like NC, SF ranges from zero to `K`. Higher values indicate better recovery of
the simulated biological trajectory. It is not divided by `K`; divide by `K`
manually only if a zero-to-one presentation is desired. Random-walk and
linear-walk scores are returned separately.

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

The returned DataFrame contains one row per workflow and the columns
`random_walk` and `linear_walk` by default.

## Gene structure recovery (GSR)

GSR evaluates recovery of known cell-type structure in an ST-like dataset
constructed from annotated single-cell data.

### 1. Required input

GSR requires:

- a cells × genes expression matrix;
- one true cell-type label per cell;
- at least two distinct cell types;
- the optional Scanpy, igraph, and leidenalg dependencies.

`evaluate_gsr` applies the same strict `> min_counts` cell filter and
post-filter zero-gene removal as NC. True labels are subset with the identical
cell mask before Leiden clustering and ARI calculation.

The true labels normally come from the source scRNA-seq `obs[cell_type_key]`
column preserved by `transform_sc_to_st`. Spatial coordinates are not used in
the GSR calculation.

### 2. Preprocessing-specific embedding

Every selected preprocessing workflow is run separately on the same ST-like
counts. For each resulting matrix, Scanpy PCA is calculated with:

```text
n_pcs_used = min(n_components, n_cells - 1, n_genes - 1)
```

The default requested value is 20. A Scanpy neighbor graph is then constructed
with 50 neighbors by default, capped at `n_cells - 1`.

### 3. Leiden resolution adjustment

Let `C_target` be the number of unique true cell types. Leiden starts at
resolution 1.0. After each clustering run:

- stop when the number of Leiden clusters is within
  `C_target ± cluster_tolerance` (default tolerance: 2);
- increase the resolution by 0.1 when too few clusters were recovered;
- decrease it by 0.1 when too many clusters were recovered;
- never reduce the resolution below 0.01;
- stop after at most 20 attempts by default.

This search uses the known number of types only to choose a comparable
clustering granularity. The identities of the labels are not used by Leiden.

### 4. Adjusted Rand index

The final Leiden assignments are compared with the true source labels using
adjusted Rand index:

```text
ARI = (RI - expected_RI) / (max_RI - expected_RI)
GSR = ARI(true cell types, Leiden clusters)
```

One indicates identical partitions, approximately zero indicates random-level
agreement, and negative values are possible when agreement is worse than the
random expectation. GSR therefore measures cell-type structure recovery, not
spatial autocorrelation or coordinate recovery.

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

`transform_sc_to_st` constructs the labeled ST-like expression matrix used for
GSR. It transfers expression and cell-type composition properties; it does not
map cells onto physical coordinates.

### 1. Read the target ST properties

Only three aggregate properties are extracted from the ST reference:

```text
target_n_cells             = st_reference.n_obs
target_n_genes             = st_reference.n_vars
target_median_reads        = median(rowSums(st_reference.X))
```

The transformation does not require matching gene names between the SC and ST
objects. It matches the panel size, not the exact ST panel identity. It also
does not copy ST observations, tissue positions, images, or spatial graphs.

### 2. Select the SC source cells

When `use_raw=True` and `sc_adata.raw` exists, counts and gene annotations are
taken from `raw`; otherwise the current `X` and `var` are used. Gene names are
made unique.

The source must contain `obs[cell_type_key]`. With the default configuration:

1. find the donor with the largest number of cells using `donor_key`;
2. retain only that donor;
3. count cells in every cell type;
4. remove types represented by fewer than 11 cells.

Set `select_largest_donor=False` to retain all donors. If the donor column is
absent, donor selection is skipped.

### 3. Rank marker genes

A temporary copy of the filtered SC object is normalized only for marker
ranking:

```text
normalize_total(target_sum=1000) -> log1p -> rank_genes_groups(t-test)
```

Up to `marker_rank_genes=50` markers are ranked for each cell type. The raw
count matrix itself is not replaced by this temporary normalized matrix.

### 4. Construct the targeted gene panel

Markers are traversed rank-first and cell-type-second. Thus the best marker
from every type is considered before the second-best marker from every type,
which prevents large cell types from dominating the panel. Duplicate genes
are skipped.

The target panel size is:

```text
min(st_reference.n_vars, sc_source.n_vars)
```

If the ranked marker lists do not fill the panel, unused SC genes are sampled
without replacement. `random_marker_percentage` can additionally replace a
specified percentage of selected markers with unused random SC genes.

### 5. Convert to raw integer counts

The selected SC matrix is converted to a dense, finite, non-negative integer
matrix. Non-integer input values are rounded to the nearest integer. Therefore
the source should normally contain raw UMI counts rather than normalized
expression.

### 6. Simulate mis-segmentation

The number of mis-segmentation events is:

```text
floor(n_source_cells * missegmentation_percentage / 100)
```

For each event, a source cell and target cell are sampled uniformly. A weight
is sampled from `{0.0, 0.1, ..., 0.9}`, and the following counts are added:

```text
target_counts += floor(source_counts * weight)
```

Source and target may be the same cell, matching the reference script.

### 7. Simulate count noise

The number of count-noise events is:

```text
floor(total_UMI * noise_percentage / 100)
```

Each event selects one cell-gene entry uniformly and adds either `-1` or `+1`
with equal probability. After all events, negative counts are truncated to
zero. The default `0.05` means `0.05%`, not 5%.

### 8. Match the ST cell count

When the SC source contains more cells than the ST reference, cells are
subsampled without replacement while approximately preserving cell-type
proportions. The allocation uses proportional counts, floor rounding, and a
largest-remainder procedure to assign unallocated cells.

When the SC source contains fewer cells than the reference, cells are not
duplicated or synthesized, so the output remains smaller than the target.

### 9. Match the median sequencing depth

Let `D_SC` be the median reads per retained SC cell after artifact simulation
and `D_ST` the target median. The binomial thinning probability is:

```text
p = min(D_ST / D_SC, 1)
```

Every count is independently thinned:

```text
Y_out_cg ~ Binomial(Y_cg, p)
```

The procedure never upsamples reads. If the source median depth is lower than
the target, counts are left unchanged.

### 10. Construct the output

The output is a new AnnData object with:

- sparse CSR raw counts in `.X`;
- the selected SC cell metadata, including true cell-type labels, in `.obs`;
- selected SC gene metadata in `.var`;
- simulation parameters and achieved target properties in
  `.uns["sc_to_st_transformation"]`.

Original SC embeddings, graphs, layers, and spatial coordinates are not copied
because they no longer correspond to the simulated expression matrix.

In summary, the workflow is:

1. optionally select the donor with the most cells;
2. remove cell types with too few source cells;
3. rank marker genes after temporary total-count normalization and log1p;
4. create a balanced panel matching the ST reference gene-panel size;
5. simulate mis-segmentation by adding fractions of source cells to targets;
6. simulate random `+1/-1` count events;
7. stratified-subsample cells to the ST reference cell count;
8. binomially thin reads toward the ST median reads per cell.

The retained source cell-type labels become GSR ground truth. The resulting
object is “ST-like” only in expression panel size, cell count, sequencing
depth, and simulated technical artifacts; it is not a spatial placement
simulation.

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

## Implementation map

- SF orchestration and KNN scoring: [`metrics.py`](../src/st_preprocess/metrics.py)
- Random-walk and linear-walk simulation: [`simulation.py`](../src/st_preprocess/simulation.py)
- GSR PCA, Leiden search, and ARI: [`metrics.py`](../src/st_preprocess/metrics.py)
- SC-to-ST construction: [`sc_to_st.py`](../src/st_preprocess/sc_to_st.py)
- Unified metric command-line script: [`evaluate_metrics.py`](../scripts/evaluate_metrics.py)
- SC-to-ST command-line script: [`sc_to_st_transformation.py`](../scripts/sc_to_st_transformation.py)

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
