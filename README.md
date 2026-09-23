# st-preprocess

`st-preprocess` is a Python toolkit for spatial-transcriptomics preprocessing.
It provides:

- the exact 371-name workflow inventory used in the 45-dataset benchmark;
- configurable size factor, overdispersion, clipping, HVG and Z-score steps;
- NumPy, sparse-matrix and AnnData interfaces;
- Figure 6 platform-specific workflow recommendations;
- NC, SF, and GSR benchmark metrics plus SC-to-ST simulation;
- streaming execution to avoid holding hundreds of matrices in memory.

## What problems this toolkit addresses

Raw spatial-transcriptomics count matrices vary in library size, sparsity, and
expression scale. These technical differences can obscure biological structure
and affect machine-learning results. `st-preprocess` converts raw counts into
controlled, reproducible representations and helps users select an appropriate
preprocessing workflow for their platform.

The processed matrices are designed for downstream machine-learning tasks such
as:

- **spatial clustering and spatial-domain identification**;
- **cell-type identification and annotation**;
- **gene-expression imputation**.

`st-preprocess` prepares the input for these analyses; the downstream
clustering, classification, annotation, or imputation model is run separately.

## Installation

```bash
git clone git@github.com:YSTLab/ST-data-preprocessing-benchmark.git
cd st-preprocess
python -m pip install .
```

For AnnData input/output:

```bash
python -m pip install ".[anndata]"
```

For SCTransform strategies:

```bash
python -m pip install ".[sctransform]"
```

## Quick start: platform recommendation

```python
import anndata as ad
from st_preprocess import preprocess_platform, recommend_strategy

adata = ad.read_h5ad("raw_counts.h5ad")

recommendation = recommend_strategy("Xenium v1")
print(recommendation.method)

processed = preprocess_platform(
    adata,
    platform="Xenium v1",
    counts_layer="counts",  # omit when raw counts are stored in adata.X
)
processed.write_h5ad("xenium_v1_preprocessed.h5ad")
```

The chosen workflow and its benchmark provenance are stored in:

```python
processed.uns["st_preprocess"]["platform_recommendation"]
```

## Run one exact strategy

```python
from st_preprocess import preprocess_adata

processed = preprocess_adata(
    adata,
    method="log(y/s + 1)_mean_hvg_Z_score",
    counts_layer="counts",
)
```

## Choose individual steps

```python
processed = preprocess_adata(
    adata,
    transformation="shifted_log",
    size_factor="mean",
    overdispersion=0.05,
    hvg=True,
    z_score=True,
    counts_layer="counts",
)
```

## Command line

```bash
st-preprocess recommend "Xenium v1"

st-preprocess adata raw.h5ad processed.h5ad \
  --platform "Xenium v1" \
  --counts-layer counts
```

Documentation is available in the [`docs/`](docs/) directory:

- [Complete tutorial](docs/tutorial.md)
- [Method semantics and fidelity](docs/methods.md)
- [NC, SF, GSR, and SC-to-ST metrics](docs/metrics.md)
- [Platform recommendation reference](docs/recommendations.md)

## Important assumptions

- Input must contain raw, finite, non-negative counts and no all-zero cells.
- The public matrix orientation is cells × genes.
- Platform recommendations are empirical rank-1 workflows from the referenced
  45-dataset benchmark and are not universal guarantees for every dataset.
- `Sanity` requires its external executable. `normalisr` and SCTransform use
  optional dependencies.
- The pure-Python scran backend follows the Bioconductor workflow but is not
  bit-for-bit identical to R scran. See the method reference before claiming
  exact numerical reproduction of the original benchmark matrices.

## Development

```bash
python -m pip install ".[dev]"
pytest
python -m build
```

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff). Add the final
manuscript DOI and repository URL before making an archival release.

## License

MIT. See [LICENSE](LICENSE).
