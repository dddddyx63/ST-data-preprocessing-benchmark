#!/usr/bin/env python3
"""Create an ST-like H5AD dataset from annotated scRNA-seq counts."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad

from st_preprocess import SCToSTConfig, transform_sc_to_st


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sc", required=True, type=Path)
    parser.add_argument("--st", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cell-type-key", default="cell_type")
    parser.add_argument("--donor-key", default="donor_id")
    parser.add_argument("--all-donors", action="store_true")
    parser.add_argument("--no-raw", action="store_true")
    parser.add_argument("--min-cells-per-type", type=int, default=11)
    parser.add_argument("--marker-rank-genes", type=int, default=50)
    parser.add_argument("--random-marker-percentage", type=float, default=0.0)
    parser.add_argument("--noise-percentage", type=float, default=0.05)
    parser.add_argument("--missegmentation-percentage", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error("output exists; use --overwrite to replace it")

    config = SCToSTConfig(
        cell_type_key=args.cell_type_key,
        donor_key=args.donor_key or None,
        select_largest_donor=not args.all_donors,
        use_raw=not args.no_raw,
        min_cells_per_type=args.min_cells_per_type,
        marker_rank_genes=args.marker_rank_genes,
        random_marker_percentage=args.random_marker_percentage,
        noise_percentage=args.noise_percentage,
        missegmentation_percentage=args.missegmentation_percentage,
        random_state=args.seed,
    )
    result = transform_sc_to_st(
        ad.read_h5ad(args.sc), ad.read_h5ad(args.st), config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(args.output, compression="gzip")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

