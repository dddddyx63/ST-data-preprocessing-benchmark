# Platform recommendation reference

The built-in recommendations are the rank-1 workflows from
[`recommendation_group_summary.csv`](../src/st_preprocess/data/recommendation_group_summary.csv),
which is bundled in both the repository and the Python wheel.

| Recommendation group | Accepted platform examples | Rank-1 workflow | Mean score |
|---|---|---|---:|
| 10x Visium | 10x Visium, Visium | `log(y/s + 1/(4α))_mean_alpha:0.1` | 0.854730 |
| Array-seq + Stereo-seq | Array-seq, Stereo-seq | `acosh(2αy/s + 1)_mean_alpha:0.05_hvg` | 0.868468 |
| Slide-seq V2 + Visium HD | Slide-seq V2, Visium HD | `Deseq2` | 0.837838 |
| Xenium 5K | Xenium 5K, Xenium Prime | `log(y/s + 1/(4α))_mean_alpha:0.01_Z_score` | 0.848498 |
| Xenium v1 | Xenium v1 | `log(y/s + 1)_mean` | 0.893544 |
| MERFISH 300-panel | MERFISH 300-panel | `acosh(2αy/s + 1)_mean_alpha:0.05` | 0.788589 |
| MERFISH 1000-panel + seqFISH + STARmap + CosMx | MERFISH 1000-panel, seqFISH+, STARmap, CosMx | `log(y/s + 1/(4α))_mean_alpha:0.01_Z_score` | 0.838224 |

Generic `MERFISH` and `Xenium` inputs are disambiguated from the gene panel
size. These recommendations are empirical benchmark summaries rather than
guarantees for every tissue or downstream task.
