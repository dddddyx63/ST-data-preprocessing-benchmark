# Changelog

## Unreleased

- Replaced the silent scran-to-log1p fallback with an explicit error.
- Documented scran fidelity and the exact meaning of Pearson `alpha:true`.
- Added regression coverage for automatic Pearson overdispersion and scran
  backend failures.

## 0.2.0 - 2026-08-08

- Added the canonical 371-strategy inventory.
- Added configurable size factor, overdispersion, clipping, HVG and Z-score.
- Added NumPy, sparse matrix and AnnData interfaces.
- Added Figure 6 platform recommendations and panel-size disambiguation.
- Added CLI commands for listing, materializing and recommending workflows.
