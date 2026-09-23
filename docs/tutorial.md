# st-preprocess tutorial

This tutorial explains how to install `st-preprocess`, inspect the canonical
371-workflow inventory, run an individual preprocessing strategy, configure
steps and parameters, and apply benchmark-derived platform recommendations to
AnnData objects.

## Supported downstream analysis tasks

`st-preprocess` addresses technical variation in raw spatial-transcriptomics
counts before they are used by machine-learning methods. It provides
configurable normalization, variance stabilization, feature selection, and
scaling workflows that produce suitable input matrices for:

- **spatial clustering and spatial-domain identification**, where technical
  count differences can distort neighborhood and cluster structure;
- **cell-type identification and annotation**, where comparable expression
  scales and informative genes improve the input to classifiers or label
  transfer methods;
- **gene-expression imputation**, where the selected preprocessing strategy
  determines the representation supplied to the imputation model.

The toolkit performs preprocessing and workflow selection. It does not itself
implement the downstream clustering, cell-typing, or imputation algorithms.

## 1. Installation

Create an isolated environment and install the package with AnnData support:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[anndata]"
```

Install the optional SCTransform dependencies when they are required:

```bash
python -m pip install ".[sctransform]"
```

Verify the installation:

```bash
st-preprocess list --preset canonical-371 | tail
```

The last line should report `Total: 371`.

## 2. Input data requirements

AnnData is the recommended public interface. The input must satisfy the
following requirements:

- `adata.X`, or the selected `adata.layers[...]`, contains raw counts;
- the matrix orientation is cells/spots × genes;
- all count values are finite and non-negative;
- strategies using SVG selection require `adata.obsm["spatial"]`;
- `obs`, `var`, `obsm`, and `uns` are preserved in the returned object.

The following example inspects the count matrix:

```python
import anndata as ad
from scipy import sparse

adata = ad.read_h5ad("input.h5ad")
counts = adata.layers["counts"] if "counts" in adata.layers else adata.X

if sparse.issparse(counts):
    minimum = counts.data.min() if counts.nnz else 0
else:
    minimum = counts.min()

print(adata.shape, minimum)
```

Do not pass an already log-transformed or standardized matrix as raw counts.

## 3. Apply the recommended workflow for a platform

Query a recommendation without running it:

```python
from st_preprocess import recommend_strategy

recommendation = recommend_strategy("10x Visium")
print(recommendation.group)
print(recommendation.method)
print(recommendation.score)
```

Apply the recommendation directly to AnnData:

```python
from st_preprocess import preprocess_platform

processed = preprocess_platform(
    adata,
    platform="10x Visium",
    counts_layer="counts",  # Remove this argument when counts are in adata.X.
)
processed.write_h5ad("visium_preprocessed.h5ad")
```

MERFISH and Xenium each have two recommendation subgroups. When an AnnData
object is passed to `preprocess_platform`, the package uses `adata.n_vars` to
select the subgroup:

```python
merfish_output = preprocess_platform(merfish_adata, platform="MERFISH")
xenium_output = preprocess_platform(xenium_adata, platform="Xenium")
```

When querying a recommendation without AnnData, provide the panel size:

```python
recommend_strategy("MERFISH", panel_size=300)
recommend_strategy("Xenium", panel_size=5000)
```

The complete recommendation table is documented in
[`recommendations.md`](recommendations.md).

Method-specific parameter semantics and numerical-fidelity notes are provided
in [`methods.md`](methods.md).

## 4. Run one canonical strategy

Inspect the canonical strategy names:

```python
from st_preprocess import Preprocessor

preprocessor = Preprocessor.canonical_371()
print(len(preprocessor.strategy_names))
print(preprocessor.strategy_names[:10])
```

Run one exact method name:

```python
output = preprocessor.transform_adata(
    adata,
    method="log(y/s + 1)_mean_hvg_Z_score",
    counts_layer="counts",
)
```

The convenience API provides the same operation:

```python
from st_preprocess import preprocess_adata

output = preprocess_adata(
    adata,
    method="acosh(2αy/s + 1)_mean_alpha:0.05",
    counts_layer="counts",
)
```

An exact method name is useful for reproducing a benchmark workflow. Use the
step-based interface when parameters need to be changed.

## 5. Configure preprocessing steps

Users do not need to construct a complete canonical method name manually:

```python
output = preprocess_adata(
    adata,
    transformation="shifted_log",
    size_factor=100,
    overdispersion=0.05,
    hvg=True,
    z_score=True,
    counts_layer="counts",
)
```

Supported transformation identifiers include:

- `log1p`
- `shifted_log`
- `acosh`
- `scran`
- `tmm`
- `deseq2`
- `pearson`
- `analytic_pearson`
- `sctransform`
- `random_quantile`
- `sanity`
- `normalisr`
- `scaled_counts`
- `raw`

Example using Pearson residuals:

```python
output = preprocess_adata(
    adata,
    transformation="pearson",
    overdispersion="auto",
    clip="sqrt_n30",
    hvg=False,
    z_score=False,
    counts_layer="counts",
)
```

Common clip settings are `"none"`, a positive numeric threshold,
`"sqrt_n"`, and `"sqrt_n30"`.

For GLM-based Pearson residuals, `overdispersion="auto"` selects the canonical
`alpha:true` workflow. In this workflow, alpha is estimated separately for
each gene and then shrunk toward an abundance-dependent trend. It is not the
Boolean value used as a numeric alpha and it is not equivalent to a fixed
alpha such as `0.01` or `0.05`.

## 6. Define a custom strategy space

`StrategySpace` can enumerate a controlled combination of parameters:

```python
from st_preprocess import Preprocessor, StrategySpace

space = StrategySpace(
    size_factors=(100, "mean"),
    overdispersion=(0.01, 0.05, "auto"),
    clips=("none", 10, "sqrt_n"),
    hvg=(False, True),
    z_score=(False, True),
    transformations=("log1p", "acosh", "pearson"),
)
preprocessor = Preprocessor(space)

for name in preprocessor.strategy_names:
    print(name)
```

Use streaming execution when several workflows must be evaluated without
retaining every result in memory:

```python
for name, matrix in preprocessor.transform_stream(
    adata,
    methods=["log(y/s + 1)", "acosh"],
):
    print(name, matrix.shape)
```

## 7. Understand the returned AnnData

The package returns a new AnnData object and does not modify the input object
in place:

- `.X` contains the processed expression matrix;
- `.layers["counts"]` contains the raw counts used for the run by default;
- `.var` is synchronized with the selected genes for HVG/SVG workflows;
- `.uns["st_preprocess"]["history"]` contains execution records;
- `.uns["st_preprocess"]["platform_recommendation"]` contains recommendation
  provenance when a platform workflow is used.

Inspect the metadata as follows:

```python
metadata = processed.uns["st_preprocess"]
print(metadata["last_strategy"])
print(metadata["last_run"])
print(metadata.get("platform_recommendation"))
```

When preprocessing an object whose `.X` is already transformed, explicitly
select the preserved count layer:

```python
second_output = preprocess_adata(
    processed,
    method="log(y/s + 1)_mean",
    counts_layer="counts",
)
```

## 8. Command-line interface

List canonical workflows:

```bash
st-preprocess list --preset canonical-371
```

Query a platform recommendation:

```bash
st-preprocess recommend "Xenium v1"
st-preprocess recommend MERFISH --panel-size 300
```

Process AnnData with a platform recommendation:

```bash
st-preprocess adata input.h5ad output.h5ad \
  --platform "Xenium v1" \
  --counts-layer counts
```

Process AnnData by selecting individual steps:

```bash
st-preprocess adata input.h5ad output.h5ad \
  --transformation shifted_log \
  --size-factor mean \
  --alpha 0.05 \
  --use-hvg \
  --use-z-score
```

Process AnnData using an exact method name:

```bash
st-preprocess adata input.h5ad output.h5ad \
  --method 'log(y/s + 1)_mean_Z_score'
```

## 9. Optional dependencies

- AnnData input/output: `python -m pip install ".[anndata]"`
- SCTransform: `python -m pip install ".[sctransform]"`
- normalisr: `python -m pip install ".[normalisr]"`
- Sanity: install the external Sanity executable and set `sanity_bin` in the
  Python API.

The base installation intentionally remains small. Install optional
dependencies only for the strategy families that require them.

## 10. Interpret benchmark recommendations

The platform recommendations are the rank-1 workflows within the Figure 6
groups, based on the combined NC, SF, and GSR benchmark ranking. They represent
the best average result for the benchmark datasets in each group; they are not
a guarantee for every new tissue, assay, or downstream analysis.

For important analyses, compare the recommended workflow with two or three
other highly ranked candidates and report whether the downstream conclusion is
stable across preprocessing choices.

## 11. Reproduce the benchmark metrics

The package also provides NC, SF, and GSR calculations and the SC-to-ST
expression transformation used to construct labeled GSR input. See
[`metrics.md`](metrics.md) for formulas, dependencies, Python examples, and
command-line scripts.
