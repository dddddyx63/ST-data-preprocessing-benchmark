# Changelog

## 0.3.1 - 2026-08-14

- Fixed automatic shifted-log and acosh workflows to use the external size
  factor encoded in each canonical method name.
- Aligned all automatic-dispersion workflows with the benchmark's seeded,
  size-factor-stratified 2,000-cell estimation protocol.
- Replaced the ordinary Pearson closed-form intercept with a fitted
  intercept-only negative-binomial GLM.
- Applied the benchmark cell and gene filters consistently in NC, SF, and GSR,
  including label alignment and post-simulation gene filtering.
- Replaced scran's quadratic-memory dense pooling design with a matrix-free
  LSMR solver and added regression tests against the dense equations.
- Reject all-zero cells before preprocessing rather than allowing methods such
  as TMM to emit non-finite output.

## 0.3.0 - 2026-08-11

- Replaced the silent scran-to-log1p fallback with an explicit error.
- Documented scran fidelity and the exact meaning of Pearson `alpha:true`.
- Added regression coverage for automatic Pearson overdispersion and scran
  backend failures.
- Added NC, SF, and GSR metric APIs, trajectory simulations, and executable
  evaluation scripts.
- Added the SC-to-ST expression transformation used to construct GSR input.

## 0.2.0 - 2026-08-08

- Added the canonical 371-strategy inventory.
- Added configurable size factor, overdispersion, clipping, HVG and Z-score.
- Added NumPy, sparse matrix and AnnData interfaces.
- Added Figure 6 platform recommendations and panel-size disambiguation.
- Added CLI commands for listing, materializing and recommending workflows.
