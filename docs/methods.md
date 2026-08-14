# Method semantics and numerical fidelity

## Canonical inventory

`Preprocessor.canonical_371()` reproduces all 371 unique workflow names in
`integrated_45_371`. The package inventory was compared directly with the
method column in the integrated result set: there were no missing or extra
names.

The inventory contains the following workflow counts:

| Family | Canonical workflows |
|---|---:|
| `log(y/s + 1)` | 16 |
| shifted log | 80 |
| acosh | 80 |
| scran, TMM, and DESeq2 | 12 |
| GLM Pearson residuals | 64 |
| analytic Pearson residuals | 64 |
| SCTransform V2 | 16 |
| randomized quantile residuals | 20 |
| Sanity and normalisr | 2 |
| scaled and raw counts | 17 |
| **Total** | **371** |

Each applicable base transformation is combined with the benchmark's HVG and
Z-score refinements.

## scran

The canonical inventory has four scran workflows:

```text
scran
scran_Z_score
scran_hvg
scran_hvg_Z_score
```

scran does not have an alpha parameter. Its size factors are estimated by the
scran pooling/deconvolution procedure rather than selected from the package's
numeric size-factor axis.

The default backend is a pure-Python approximation of the Bioconductor
sequence `quickCluster` → `computeSumFactors` → `logNormCounts`. It preserves
the intended algorithm but does not produce bit-for-bit identical matrices to
R scran because clustering and cross-cluster rescaling differ. The package
raises an error if this backend fails; it never silently returns log1p output
under a scran method name.

The pooling equations are solved with a matrix-free LSMR operator. This is
numerically equivalent to the previous dense least-squares design on tested
fixtures while avoiding quadratic memory growth in the number of cells.

Use the original R/Bioconductor benchmark pipeline when exact reconstruction
of the published scran matrices is required.

## GLM Pearson residuals

The 64 canonical GLM Pearson workflows use four alpha settings:

```text
0.01, 0.05, 0.1, true
```

Each alpha is combined with four clipping settings and four no-HVG/HVG and
no-Z-score/Z-score refinements.

For fixed numeric alpha, residuals use

```text
(y - μ) / sqrt(μ + alpha * μ²)
```

where μ is fitted using an intercept-only negative-binomial GLM with library
size offsets.

`alpha:true` has a specific statistical meaning: alpha is estimated per gene
and then empirical-Bayes shrinkage is applied to the abundance-dependent
dispersion trend. Cells are stably ranked by the size factor used by the
workflow, split into 2,000 contiguous strata, and one cell per stratum is
sampled with seed 42; datasets with at most 2,000 cells use every cell. The
same estimated alpha vector is then applied to the complete matrix. The public
API accepts `overdispersion="auto"` or
`overdispersion="true"` and maps either value to this workflow.

The GLM family does not include `alpha:0` in the canonical 371 inventory.

## Analytic Pearson residuals

The 64 analytic Pearson workflows use:

```text
0, 0.01, 0.05, 0.1
```

The analytic mean is obtained from the outer product of gene totals and
normalized library-size factors, without fitting a per-gene GLM.

There is no separate canonical analytic `alpha:true` workflow. In the
reference transformation, Boolean `TRUE` for analytic Pearson residuals maps
to a fixed value of `0.01`; retaining both names would duplicate the same
transformation. The canonical set therefore keeps `alpha:0.01` and omits the
redundant `alpha:true` name.

## Clipping

The four canonical clipping settings are:

- `none`: do not clip residuals;
- `10`: clip to the interval `[-10, 10]`;
- `sqrt_n`: clip to `[-sqrt(n), sqrt(n)]`;
- `sqrt_n30`: clip to `[-sqrt(n/30), sqrt(n/30)]`.

Here, `n` is the number of cells or spatial observations.

## Validation scope

The following checks are part of the project validation:

- exact equality between the 371-name package inventory and the integrated
  benchmark inventory;
- finite-output and selection tests for `pearson alpha:true`;
- representative numerical comparison with `transformGamPoi 1.16.0`;
- explicit failure rather than method substitution when scran cannot run;
- 21 existing public-API and recommendation tests.

Numerical agreement on representative input does not establish equivalence
for every possible sparse, degenerate, or extremely large dataset. Exact
paper-level reproduction should use the original software versions and
benchmark environment recorded by the study.
