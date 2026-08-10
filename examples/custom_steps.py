"""Apply one preprocessing workflow selected by individual steps."""

import anndata as ad

from st_preprocess import preprocess_adata


adata = ad.read_h5ad("input.h5ad")
processed = preprocess_adata(
    adata,
    transformation="shifted_log",
    size_factor="mean",
    overdispersion=0.05,
    hvg=True,
    z_score=True,
    counts_layer="counts",
)
processed.write_h5ad("processed.h5ad")

